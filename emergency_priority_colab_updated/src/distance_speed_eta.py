"""Distance, speed and ETA utilities for the emergency traffic prototype."""

import math


def calculate_distance(x1, y1, x2, y2):
    """Return straight-line distance between two points in metres."""
    values = (x1, y1, x2, y2)

    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Coordinates must be finite numbers.")

    return math.hypot(float(x2) - float(x1), float(y2) - float(y1))


def calculate_eta(distance_m, speed_m_s):
    """
    Estimate arrival time in seconds.
    Returns None when speed is zero or negative.
    """
    distance_m = float(distance_m)
    speed_m_s = float(speed_m_s)

    if not math.isfinite(distance_m) or distance_m < 0:
        raise ValueError("Distance must be finite and non-negative.")

    if not math.isfinite(speed_m_s):
        raise ValueError("Speed must be finite.")

    if speed_m_s <= 0:
        return None

    return distance_m / speed_m_s


def estimate_vehicle(x, y, junction_x, junction_y, speed_m_s):
    """Return approximate distance, speed and ETA for one vehicle."""
    distance_m = calculate_distance(x, y, junction_x, junction_y)
    eta_s = calculate_eta(distance_m, speed_m_s)

    return {
        "distance_m": round(distance_m, 2),
        "speed_m_s": round(float(speed_m_s), 2),
        "eta_s": round(eta_s, 2) if eta_s is not None else None,
    }
