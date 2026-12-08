
"""Multi-frame emergency vehicle verification."""

import pandas as pd


EMERGENCY_CLASSES = {
    "ambulance",
    "ambulance_108",
    "ambulance_sol",
    "fire_truck",
    "police",
}


def verify_emergency_tracks(
    detections,
    min_confirmed_frames=3,
    confidence_threshold=0.40
):
    required = {
        "frame_index",
        "track_id",
        "class_name",
        "confidence"
    }

    missing = required.difference(detections.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if min_confirmed_frames < 1:
        raise ValueError("min_confirmed_frames must be at least 1.")

    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1.")

    df = detections.copy()

    df["confidence"] = pd.to_numeric(
        df["confidence"], errors="coerce"
    )
    df["frame_index"] = pd.to_numeric(
        df["frame_index"], errors="coerce"
    )

    df["class_name"] = df["class_name"].astype(str).str.lower().str.strip()

    df = df[
        df["class_name"].isin(EMERGENCY_CLASSES)
        & df["track_id"].notna()
        & df["frame_index"].notna()
        & df["confidence"].between(0, 1)
    ].copy()

    columns = [
        "track_id",
        "predicted_class",
        "unique_emergency_frames",
        "confirmed_frames",
        "max_confidence",
        "mean_confidence",
        "verified"
    ]

    if df.empty:
        return pd.DataFrame(columns=columns)

    # Count each track only once per frame.
    # If duplicate boxes exist, retain the highest-confidence box.
    df = (
        df.sort_values("confidence", ascending=False)
          .drop_duplicates(["track_id", "frame_index"])
    )

    results = []

    for track_id, group in df.groupby("track_id"):

        confirmed = group[
            group["confidence"] >= confidence_threshold
        ]

        predicted_class = group["class_name"].mode().iloc[0]

        results.append({
            "track_id": track_id,
            "predicted_class": predicted_class,
            "unique_emergency_frames": int(group["frame_index"].nunique()),
            "confirmed_frames": int(confirmed["frame_index"].nunique()),
            "max_confidence": float(group["confidence"].max()),
            "mean_confidence": float(group["confidence"].mean()),
            "verified": (
                confirmed["frame_index"].nunique()
                >= min_confirmed_frames
            )
        })

    return pd.DataFrame(results, columns=columns)
