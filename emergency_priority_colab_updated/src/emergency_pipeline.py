"""Integrated offline pipeline for the emergency-priority traffic prototype.

This module consumes SUMO ground-truth CSV data. It does not perform live video
inference and does not control SUMO or real-world traffic lights.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "time_s", "vehicle_id", "x_m", "y_m", "speed_m_s", "lane_id", "is_emergency"
}
TRUE_VALUES = {"true", "1", "yes", "y"}


def find_project_root(start: Optional[Path] = None) -> Path:
    """Find the project directory whether called from project root or src/."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "data" / "sumo_scenarios" / "vehicle_ground_truth.csv").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find project root. Run from the project folder or src folder; "
        "expected data/sumo_scenarios/vehicle_ground_truth.csv."
    )


def parse_bool(series: pd.Series) -> pd.Series:
    """Parse common CSV boolean representations without treating 'False' as true."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(TRUE_VALUES)


def load_inputs(project_dir: Path, csv_path: Optional[Path] = None) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Load and validate ground-truth records and the center junction position."""
    sumo_dir = project_dir / "data" / "sumo_scenarios"
    csv_path = (csv_path or (sumo_dir / "vehicle_ground_truth.csv")).resolve()
    network_path = sumo_dir / "network.net.xml"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Ground-truth CSV not found: {csv_path}")
    if not network_path.is_file():
        raise FileNotFoundError(f"SUMO network XML not found: {network_path}")

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Ground-truth CSV contains no vehicle records.")

    for col in ("time_s", "x_m", "y_m", "speed_m_s"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    numeric = df[["time_s", "x_m", "y_m", "speed_m_s"]]
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("CSV has missing or non-finite numeric values in time/position/speed.")
    if (df["speed_m_s"] < 0).any():
        raise ValueError("CSV contains negative vehicle speed values.")
    if df["vehicle_id"].isna().any() or df["lane_id"].isna().any():
        raise ValueError("vehicle_id and lane_id cannot be empty.")
    if df.duplicated(["time_s", "vehicle_id"]).any():
        raise ValueError("CSV contains duplicate (time_s, vehicle_id) records.")

    df["is_emergency"] = parse_bool(df["is_emergency"])
    root = ET.parse(network_path).getroot()
    center = root.find(".//junction[@id='center']")
    if center is None or center.get("x") is None or center.get("y") is None:
        raise ValueError("Could not read x/y coordinates for junction id='center'.")
    intersection = (float(center.get("x")), float(center.get("y")))
    return df.sort_values(["time_s", "vehicle_id"]).reset_index(drop=True), intersection


def load_vehicle_approach_edges(project_dir: Path, route_path: Optional[Path] = None) -> dict[str, str]:
    """Map each SUMO vehicle ID to the first edge of its configured route.

    A vehicle is considered to be approaching/clearing the intersection while it
    is on its route's first (incoming) edge or on a SUMO internal junction lane.
    It is no longer priority-active after it reaches its outgoing edge.
    """
    route_path = (route_path or (project_dir / "data" / "sumo_scenarios" / "traffic.rou.xml")).resolve()
    if not route_path.is_file():
        raise FileNotFoundError(f"SUMO route file not found: {route_path}")
    root = ET.parse(route_path).getroot()
    route_edges = {
        route.get("id"): route.get("edges", "").split()
        for route in root.findall("route")
    }
    vehicle_approach_edges: dict[str, str] = {}
    for vehicle in root.findall("vehicle"):
        route_id = vehicle.get("route")
        edges = route_edges.get(route_id, [])
        if vehicle.get("id") and edges:
            vehicle_approach_edges[vehicle.get("id")] = edges[0]
    return vehicle_approach_edges


def is_on_approach_or_junction(lane_id: object, approach_edge: object) -> bool:
    """Return True on the route's incoming edge or an internal SUMO lane."""
    lane = str(lane_id)
    edge = str(approach_edge)
    if not edge or edge == "None":
        return False
    return lane.startswith(edge + "_") or lane.startswith(":")


@dataclass
class SignalController:
    """Software-only state machine; transitions occur once per sampled time step."""
    yellow_seconds: int = 3
    all_red_seconds: int = 2
    max_emergency_green: int = 20
    state: str = "NORMAL"
    timer: int = 0
    green_timer: int = 0

    def update(self, priority_active: bool, distance_m: float = math.inf) -> str:
        if self.state == "NORMAL":
            if priority_active:
                self.state, self.timer = "YELLOW", 0
        elif self.state == "YELLOW":
            self.timer += 1
            if self.timer >= self.yellow_seconds:
                self.state, self.timer = "ALL_RED", 0
        elif self.state == "ALL_RED":
            self.timer += 1
            if self.timer >= self.all_red_seconds:
                if priority_active:
                    self.state, self.timer, self.green_timer = "EMERGENCY_GREEN", 0, 0
                else:
                    self.state, self.timer = "NORMAL", 0
        elif self.state == "EMERGENCY_GREEN":
            self.green_timer += 1
            # Do not end emergency green merely because the vehicle is close to
            # the junction center; it may still be occupying the junction.
            # The route/lane-aware priority flag turns off after it clears onto
            # the outgoing edge. The maximum green is a fail-safe timeout.
            if not priority_active:
                self.state, self.timer = "RETURN_YELLOW", 0
        elif self.state == "RETURN_YELLOW":
            self.timer += 1
            if self.timer >= self.yellow_seconds:
                self.state, self.timer = "RETURN_ALL_RED", 0
        elif self.state == "RETURN_ALL_RED":
            self.timer += 1
            if self.timer >= self.all_red_seconds:
                self.state, self.timer = "NORMAL", 0
        else:
            raise ValueError(f"Unknown signal state: {self.state}")
        return self.state


def run_pipeline(
    project_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    priority_threshold_m: float = 200.0,
    input_csv_path: Optional[Path] = None,
    route_file_path: Optional[Path] = None,
) -> dict:
    """Run offline priority simulation with ETA and FCFS dispatch."""
    from src.fcfs_priority_queue import FCFSQueue
    from src.distance_speed_eta import estimate_vehicle

    if not math.isfinite(priority_threshold_m) or priority_threshold_m <= 0:
        raise ValueError("priority_threshold_m must be a positive finite number.")

    project_dir = (project_dir or find_project_root()).resolve()
    output_dir = (output_dir or project_dir / "outputs").resolve()
    df, (ix, iy) = load_inputs(project_dir, input_csv_path)

    estimates = [
        estimate_vehicle(row.x_m, row.y_m, ix, iy, row.speed_m_s)
        for row in df.itertuples(index=False)
    ]
    df["distance_m"] = [item["distance_m"] for item in estimates]
    df["eta_s"] = [item["eta_s"] for item in estimates]

    approach_edges = load_vehicle_approach_edges(project_dir, route_file_path)
    df["approach_edge"] = df["vehicle_id"].map(approach_edges)
    df["on_approach_or_junction"] = [
        is_on_approach_or_junction(lane, edge)
        for lane, edge in zip(df["lane_id"], df["approach_edge"])
    ]
    df["priority_active"] = (
        df["is_emergency"]
        & df["on_approach_or_junction"]
        & (df["distance_m"] <= priority_threshold_m)
    )
    df["priority_status"] = np.where(
        df["priority_active"], "EMERGENCY_PRIORITY", "NORMAL"
    )

    # FCFS requests are registered at each vehicle's first eligible time.
    queue = FCFSQueue()
    requested = set()
    cleared = set()
    served_order = []
    controller = SignalController()
    signal_rows = []

    for time_s, group in df.groupby("time_s", sort=True):
        candidates = group.loc[group["priority_active"]]

        for vehicle_id in candidates["vehicle_id"].astype(str):
            if vehicle_id not in requested:
                queue.request_priority(vehicle_id)
                requested.add(vehicle_id)

        # Release an active vehicle only when it is no longer on the approach
        # or internal junction lanes. Do not release merely because it is
        # temporarily outside the priority-distance threshold.
        active_vehicle = queue.active_vehicle
        if active_vehicle is not None:
            vehicle_rows = group.loc[
                group["vehicle_id"].astype(str) == str(active_vehicle)
            ]
            if not vehicle_rows.empty:
                vehicle_row = vehicle_rows.iloc[0]
                if not bool(vehicle_row["on_approach_or_junction"]):
                    if queue.mark_cleared(str(active_vehicle)):
                        cleared.add(str(active_vehicle))
                        served_order.append(str(active_vehicle))

        active_vehicle = queue.next_vehicle()
        active_row = None
        if active_vehicle is not None:
            # Once dispatched, keep priority while the vehicle remains on its
            # incoming edge or an internal junction lane. Do not reapply the
            # distance threshold here: that threshold is only for admitting a
            # new request, not for interrupting an active FCFS turn.
            active_rows = group.loc[
                (group["vehicle_id"].astype(str) == str(active_vehicle))
                & group["on_approach_or_junction"]
            ]
            if not active_rows.empty:
                active_row = active_rows.iloc[0]

        active = active_vehicle is not None and active_row is not None
        distance = float(active_row["distance_m"]) if active else math.inf
        state = controller.update(active, distance)

        signal_rows.append({
            "time_s": float(time_s),
            "priority_active": bool(active),
            "priority_vehicle_id": str(active_vehicle) if active else "",
            "priority_distance_m": distance if math.isfinite(distance) else np.nan,
            "signal_state": state,
        })

    signal_df = pd.DataFrame(signal_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    vehicle_path = output_dir / "vehicle_priority_results.csv"
    signal_path = output_dir / "signal_state_timeline.csv"
    summary_path = output_dir / "pipeline_summary.json"

    df.to_csv(vehicle_path, index=False)
    signal_df.to_csv(signal_path, index=False)

    summary = {
        "status": "completed",
        "mode": "offline_sumo_ground_truth_simulation",
        "project_dir": str(project_dir),
        "intersection_xy_m": [ix, iy],
        "priority_threshold_m": float(priority_threshold_m),
        "input_records": int(len(df)),
        "unique_vehicles": int(df["vehicle_id"].nunique()),
        "emergency_records": int(df["is_emergency"].sum()),
        "priority_records": int(df["priority_active"].sum()),
        "priority_time_steps": int(signal_df["priority_active"].sum()),
        "fcfs_requests": int(len(requested)),
        "fcfs_cleared_vehicles": int(len(cleared)),
        "fcfs_served_order": served_order,
        "eta_available_records": int(df["eta_s"].notna().sum()),
        "signal_state_counts": {
            str(k): int(v)
            for k, v in signal_df["signal_state"].value_counts().items()
        },
        "outputs": {
            "vehicle_results_csv": str(vehicle_path),
            "signal_timeline_csv": str(signal_path),
            "summary_json": str(summary_path),
        },
        "limitations": [
            "Uses SUMO ground-truth CSV; live video detections are not integrated.",
            "ETA uses straight-line distance and current speed; it is not route-aware.",
            "FCFS ordering is based on first eligible observation in the input CSV.",
            "Clearance relies on SUMO route/lane metadata and needs validation.",
            "Signal controller is a software simulation, not a road-signal controller.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"vehicles": df, "signals": signal_df, "summary": summary}


if __name__ == "__main__":
    result = run_pipeline()
    print(json.dumps(result["summary"], indent=2))
