"""Fail-closed emergency-vehicle classifier adapter for video detections.

This module expects a *trained Ultralytics YOLO classification model* whose class
names explicitly include at least one emergency class (ambulance, fire_truck,
police_car) and a normal-vehicle class. The bundled COCO detection weights are
not a valid classifier and are deliberately rejected.

Classification eligibility is an intermediate signal only. This module does not
control traffic lights or itself enable the priority controller.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd

EMERGENCY_CLASSES = {"ambulance", "fire_truck", "fire_engine", "police_car", "police_vehicle", "firetruck", "police"}
NORMAL_CLASSES = {"normal_vehicle", "regular_vehicle", "non_emergency_vehicle", "car", "bus", "truck", "motorcycle", "van"}
REQUIRED_COLUMNS = {"frame_index", "x1", "y1", "x2", "y2", "class_name"}


def normalize_label(label: Any) -> str:
    """Normalize model class labels to a predictable snake_case form."""
    value = re.sub(r"[^a-z0-9]+", "_", str(label).strip().lower()).strip("_")
    aliases = {
        "fire_truck": "fire_truck", "fire_engine": "fire_engine", "firetruck": "firetruck",
        "police_car": "police_car", "police_vehicle": "police_vehicle",
        "ambulance": "ambulance", "regular_car": "normal_vehicle",
        "normal_car": "normal_vehicle", "non_emergency_car": "normal_vehicle",
    }
    return aliases.get(value, value)


def validate_classifier_classes(names: Any) -> dict[int, str]:
    """Return normalized names or raise if model is not an explicit EV classifier."""
    if isinstance(names, list):
        items = enumerate(names)
    elif isinstance(names, dict):
        items = names.items()
    else:
        raise ValueError("Classifier model must expose class names as a list or dict.")
    normalized = {int(k): normalize_label(v) for k, v in items}
    labels = set(normalized.values())
    has_emergency = bool(labels & EMERGENCY_CLASSES)
    has_normal = bool(labels & NORMAL_CLASSES)
    if not has_emergency or not has_normal:
        raise ValueError(
            "Classifier weights are not suitable: class names must explicitly include "
            "at least one emergency class (e.g. ambulance/fire_truck/police_car) and "
            "one normal-vehicle class. The bundled COCO detection model cannot be used here."
        )
    return normalized


def _prediction_label(result: Any, names: dict[int, str]) -> tuple[str, float]:
    """Read top-1 label/confidence from an Ultralytics classification result."""
    probs = getattr(result, "probs", None)
    if probs is None:
        raise ValueError("Classifier returned no classification probabilities (result.probs).")
    top1 = getattr(probs, "top1", None)
    top1conf = getattr(probs, "top1conf", None)
    if top1 is None or top1conf is None:
        raise ValueError("Classifier result must provide probs.top1 and probs.top1conf.")
    if hasattr(top1, "item"):
        top1 = top1.item()
    if hasattr(top1conf, "item"):
        top1conf = top1conf.item()
    return names[int(top1)], float(top1conf)


def classify_video_detections(
    detections_csv: Path | str,
    video_path: Path | str,
    classifier_weights: Path | str,
    output_csv: Optional[Path | str] = None,
    confidence_threshold: float = 0.80,
    model: Any = None,
) -> dict:
    """Classify each detected vehicle crop using an explicit trained classifier.

    Outputs classification labels and ``priority_eligible`` candidates. It does
    not send requests to the signal controller. Missing/invalid weights raise a
    clear error rather than guessing emergency status from COCO labels.
    """
    if not 0 < confidence_threshold < 1:
        raise ValueError("confidence_threshold must be between 0 and 1")
    csv_path, video_path = Path(detections_csv).resolve(), Path(video_path).resolve()
    weights_path = Path(classifier_weights).resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Detection CSV not found: {csv_path}")
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if model is None:
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Trained emergency classifier weights not found: {weights_path}. "
                "Add a validated YOLO classification checkpoint before running this stage."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("Install Ultralytics in the active environment: pip install ultralytics") from exc
        model = YOLO(str(weights_path))
    class_names = validate_classifier_classes(getattr(model, "names", None))

    detections = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(detections.columns)
    if missing:
        raise ValueError(f"Detection CSV is missing required columns: {sorted(missing)}")
    for col, default in (("emergency_classification", "NOT_CLASSIFIED"),
                         ("classifier_confidence", 0.0), ("priority_eligible", False)):
        detections[col] = default

    try:
        import cv2
    except ImportError as exc:
        raise ImportError("OpenCV is required: pip install opencv-python") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not open source video: {video_path}")
    current_frame = -1
    frame = None
    classified = 0
    eligible = 0
    try:
        for idx, row in detections.iterrows():
            frame_idx = int(row["frame_index"])
            if frame_idx != current_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                current_frame = frame_idx
                if not ok:
                    continue
            h, w = frame.shape[:2]
            x1 = max(0, min(w, int(float(row["x1"]))))
            y1 = max(0, min(h, int(float(row["y1"]))))
            x2 = max(0, min(w, int(float(row["x2"]))))
            y2 = max(0, min(h, int(float(row["y2"]))))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            predictions = model.predict(source=crop, verbose=False)
            if not predictions:
                continue
            label, score = _prediction_label(predictions[0], class_names)
            detections.at[idx, "emergency_classification"] = label
            detections.at[idx, "classifier_confidence"] = score
            is_emergency = label in EMERGENCY_CLASSES and score >= confidence_threshold
            detections.at[idx, "priority_eligible"] = bool(is_emergency)
            classified += 1
            eligible += int(is_emergency)
    finally:
        cap.release()

    out = Path(output_csv).resolve() if output_csv else csv_path.with_name("video_detections_classified.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    detections.to_csv(out, index=False)
    summary = {
        "status": "completed", "classified_rows": classified,
        "detection_rows": int(len(detections)), "priority_eligible_candidates": eligible,
        "confidence_threshold": confidence_threshold, "classifier_weights": str(weights_path),
        "classification_output_csv": str(out),
        "priority_controller_enabled": False,
        "safety_note": "Eligible rows are classifier candidates only; controller integration and validation are separate steps.",
    }
    summary_path = out.with_name("emergency_classification_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_json"] = str(summary_path)
    return {"detections": detections, "summary": summary}


def inspect_classification_dataset(dataset_dir: Path | str) -> dict:
    """Audit a YOLO classification dataset without training or changing files.

    Expected structure: train/<class>/* and val/<class>/*; test/<class>/* optional.
    """
    root = Path(dataset_dir).resolve()
    report = {"dataset_dir": str(root), "exists": root.is_dir(), "splits": {}, "ready": False, "issues": []}
    if not root.is_dir():
        report["issues"].append("Dataset folder does not exist.")
        return report
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            if split in ("train", "val"):
                report["issues"].append(f"Required split missing: {split}/")
            continue
        classes = {}
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            classes[class_dir.name] = sum(1 for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
        report["splits"][split] = {"classes": classes, "image_count": sum(classes.values())}
        if not classes:
            report["issues"].append(f"No class subfolders found under {split}/")
    if "train" in report["splits"] and "val" in report["splits"]:
        train_classes = set(report["splits"]["train"]["classes"])
        val_classes = set(report["splits"]["val"]["classes"])
        if train_classes != val_classes:
            report["issues"].append("Train and validation class folders do not match.")
        labels = {normalize_label(x) for x in train_classes}
        if not labels & EMERGENCY_CLASSES:
            report["issues"].append("No explicit emergency class folder (e.g. ambulance/fire_truck/police_car).")
        if not labels & NORMAL_CLASSES:
            report["issues"].append("No normal/non-emergency vehicle class folder.")
        if report["splits"]["train"]["image_count"] == 0 or report["splits"]["val"]["image_count"] == 0:
            report["issues"].append("Train and validation splits must contain images.")
    report["ready"] = not report["issues"]
    return report
