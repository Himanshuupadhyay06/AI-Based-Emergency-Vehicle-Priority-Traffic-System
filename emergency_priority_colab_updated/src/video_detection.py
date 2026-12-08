
"""Video-based emergency vehicle detection and tracking.

Input: Pre-recorded traffic video.
Detection: Custom-trained YOLOv8 model.
Tracking: ByteTrack.

Emergency detections are candidates only. Signal priority is not activated
until emergency verification and lane mapping are completed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import pandas as pd


# Only actual emergency vehicle classes are eligible.
# Accessory classes such as ambulance_lamp and firelamp are excluded.
EMERGENCY_CLASS_NAMES = {
    "ambulance",
    "ambulance_108",
    "ambulance_sol",
    "fire_truck",
    "fire_engine",
    "police",
}


def _as_scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, RuntimeError):
            pass
    return value


def _normalize_class_name(class_name: str) -> str:
    return (
        str(class_name)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def _is_emergency_candidate(class_name: str) -> bool:
    normalized_name = _normalize_class_name(class_name)
    return normalized_name in EMERGENCY_CLASS_NAMES


def detections_from_result(
    result: Any,
    class_names: dict,
    frame_index: int,
    time_s: float,
) -> list[dict]:

    rows: list[dict] = []

    boxes = getattr(result, "boxes", None)

    if boxes is None:
        return rows

    for box in boxes:

        cls_value = _as_scalar(box.cls[0])
        conf_value = _as_scalar(box.conf[0])

        xyxy = box.xyxy[0]

        if hasattr(xyxy, "tolist"):
            xyxy = xyxy.tolist()
        else:
            xyxy = list(xyxy)

        class_id = int(cls_value)

        class_name = str(
            class_names.get(class_id, class_id)
        )

        track_id = None

        raw_id = getattr(box, "id", None)

        if raw_id is not None:
            try:
                track_id = int(_as_scalar(raw_id[0]))
            except (
                TypeError,
                ValueError,
                IndexError,
                RuntimeError,
            ):
                track_id = None

        emergency_candidate = _is_emergency_candidate(
            class_name
        )

        # Normal vehicles are NOT_CLASSIFIED.
        # Emergency candidates remain PENDING_VERIFICATION.
        emergency_classification = (
            "PENDING_VERIFICATION"
            if emergency_candidate
            else "NOT_CLASSIFIED"
        )

        rows.append({
            "frame_index": int(frame_index),
            "time_s": round(float(time_s), 4),
            "track_id": track_id,
            "class_id": class_id,
            "class_name": class_name,
            "confidence": float(conf_value),
            "x1": float(xyxy[0]),
            "y1": float(xyxy[1]),
            "x2": float(xyxy[2]),
            "y2": float(xyxy[3]),
            "emergency_candidate": emergency_candidate,
            "emergency_classification": emergency_classification,
            "priority_eligible": False,
        })

    return rows


def run_video_detection(
    project_dir: Optional[Path] = None,
    video_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    confidence: float = 0.05,
    frame_stride: int = 1,
    max_frames: Optional[int] = None,
    imgsz: int = 1280,
    model: Any = None,
) -> dict:

    """Run custom YOLOv8 + ByteTrack on a pre-recorded video."""

    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    if not isinstance(frame_stride, int) or frame_stride < 1:
        raise ValueError("frame_stride must be an integer >= 1")

    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be >= 1 when supplied")

    if not isinstance(imgsz, int) or imgsz < 32:
        raise ValueError("imgsz must be an integer >= 32")

    if project_dir is None:
        project_dir = Path(__file__).resolve().parents[1]

    project_dir = Path(project_dir).resolve()

    video_dir = project_dir / "data" / "generated_videos"

    # ------------------------------------------------------
    # VIDEO INPUT
    # ------------------------------------------------------

    if video_path is None:

        preferred_video = video_dir / "ambulance_test.mp4"

        if preferred_video.is_file():
            video_path = preferred_video

        else:
            candidates = sorted(video_dir.glob("*.mp4"))

            if not candidates:
                raise FileNotFoundError(
                    f"No MP4 files found in {video_dir}"
                )

            video_path = candidates[0]

    video_path = Path(video_path).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video file not found: {video_path}"
        )

    # ------------------------------------------------------
    # CUSTOM YOLO MODEL
    # ------------------------------------------------------

    if model_path is None:
        model_path = (
            project_dir
            / "runs"
            / "detect"
            / "emergency_yolov8n_finetune_15epochs"
            / "weights"
            / "best.pt"
        )

    model_path = Path(model_path).resolve()

    if model is None:

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Custom YOLO weights not found: {model_path}"
            )

        try:
            from ultralytics import YOLO

        except ImportError as exc:
            raise ImportError(
                "Ultralytics is not installed. "
                "Install using: pip install ultralytics"
            ) from exc

        model = YOLO(str(model_path))

    # ------------------------------------------------------
    # OPENCV
    # ------------------------------------------------------

    try:
        import cv2

    except ImportError as exc:
        raise ImportError(
            "OpenCV is required: pip install opencv-python"
        ) from exc

    # ------------------------------------------------------
    # OUTPUT FILES
    # ------------------------------------------------------

    output_dir = Path(
        output_dir
        or project_dir / "outputs" / "stage8_1_video_detection"
    ).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "video_detections.csv"

    annotated_path = (
        output_dir / "video_detections_annotated.mp4"
    )

    summary_path = (
        output_dir / "video_detection_summary.json"
    )

    # ------------------------------------------------------
    # OPEN VIDEO
    # ------------------------------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"OpenCV could not open video: {video_path}"
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError(
            f"Invalid video metadata: "
            f"fps={fps}, size={width}x{height}"
        )

    writer = cv2.VideoWriter(
        str(annotated_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        raise RuntimeError(
            f"Could not create annotated video: {annotated_path}"
        )

    # ------------------------------------------------------
    # DETECTION AND TRACKING
    # ------------------------------------------------------

    rows: list[dict] = []

    frame_index = 0
    processed_frames = 0

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            should_infer = (
                frame_index % frame_stride == 0
            )

            can_infer = (
                max_frames is None
                or processed_frames < max_frames
            )

            if should_infer and can_infer:

                results = model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=confidence,
                    imgsz=imgsz,
                    verbose=False,
                )

                result = results[0]

                names = getattr(
                    result,
                    "names",
                    getattr(model, "names", {}),
                )

                rows.extend(
                    detections_from_result(
                        result,
                        names,
                        frame_index,
                        frame_index / fps,
                    )
                )

                annotated_frame = result.plot()
                writer.write(annotated_frame)

                processed_frames += 1

            else:
                writer.write(frame)

            frame_index += 1

    finally:
        cap.release()
        writer.release()

    # ------------------------------------------------------
    # SAVE DETECTION CSV
    # ------------------------------------------------------

    columns = [
        "frame_index",
        "time_s",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "emergency_candidate",
        "emergency_classification",
        "priority_eligible",
    ]

    detections = pd.DataFrame(rows, columns=columns)

    detections.to_csv(csv_path, index=False)

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    emergency_detections = detections[
        detections["emergency_candidate"] == True
    ]

    summary = {
        "status": "completed",
        "mode": "custom_yolov8_bytetrack_video",
        "video_path": str(video_path),
        "model_path": str(model_path),
        "video_fps": fps,
        "video_width": width,
        "video_height": height,
        "video_frame_count": frame_count,
        "frames_read": frame_index,
        "frames_inferred": processed_frames,
        "frame_stride": frame_stride,
        "confidence_threshold": confidence,
        "image_size": imgsz,
        "detection_rows": len(detections),
        "unique_track_ids": (
            int(detections["track_id"].nunique())
            if not detections.empty
            else 0
        ),
        "emergency_candidate_rows": len(emergency_detections),
        "emergency_candidate_track_ids": (
            emergency_detections["track_id"]
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        ),
        "class_counts": {
            str(key): int(value)
            for key, value
            in detections["class_name"].value_counts().items()
        },
        "emergency_classification": "PENDING_VERIFICATION",
        "priority_activation_enabled": False,
        "outputs": {
            "detections_csv": str(csv_path),
            "annotated_video": str(annotated_path),
            "summary_json": str(summary_path),
        },
    }

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return {
        "detections": detections,
        "summary": summary,
    }
