"""Video-driven emergency request integration with the SUMO FCFS controller.

Input:
    outputs/stage8_2_lane_identification/video_verified_lane_mapping.csv

The video track ID is never treated as a SUMO vehicle ID.
A verified video request is matched to an actual SUMO emergency vehicle
on the configured SUMO approach lane. The lane mapping and scene timing
are provisional simulation assumptions.

Simulation prototype only. Never connect this controller to public-road signals.
"""

from pathlib import Path
from collections import deque
import csv
import json
import shutil
import traci

from distance_speed_eta import calculate_eta


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

CONFIG_FILE = ROOT / "outputs" / "red_light_test" / "emergency_priority_fcfs_test.sumocfg"
OUTPUT_DIR = ROOT / "outputs" / "red_light_test" / "traci_fcfs_results"

VIDEO_REQUEST_CSV = (
    ROOT / "outputs" / "stage8_2_lane_identification"
    / "video_verified_lane_mapping.csv"
)

TLS_ID = "center"
MAX_SIMULATION_TIME = 180

YELLOW_SECONDS = 3
ALL_RED_SECONDS = 2

# Provisional mapping based on the current video ROI and SUMO network.
VIDEO_LANE_TO_SUMO = {
    "VIDEO_APPROACH_1": {
        "sumo_lane_id": "N_C_0",
        "sumo_edge_id": "N_C",
        "tls_id": "center",
        "tls_link_index": 1,
        "mapping_status": "PROVISIONAL_SIMULATION_MAPPING",
    }
}


# ==========================================================
# UTILITY FUNCTIONS
# ==========================================================

def find_sumo_binary():
    binary = shutil.which("sumo")
    if binary:
        return binary

    candidates = [
        Path(r"C:\Program Files (x86)\SUMO\bin\sumo.exe"),
        Path(r"C:\Program Files\SUMO\bin\sumo.exe"),
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(
        "SUMO executable was not found. Check your SUMO installation."
    )


def is_emergency_vehicle(vehicle_id):
    vehicle_type = traci.vehicle.getTypeID(vehicle_id).lower()
    vehicle_name = vehicle_id.lower()

    return (
        "ambulance" in vehicle_type
        or "ambulance" in vehicle_name
        or "fire" in vehicle_type
        or "police" in vehicle_type
    )


def is_ambulance(vehicle_id):
    vehicle_type = traci.vehicle.getTypeID(vehicle_id).lower()
    vehicle_name = vehicle_id.lower()
    return "ambulance" in vehicle_type or "ambulance" in vehicle_name


def make_yellow_state(current_state):
    return "".join(
        "y" if char in ("G", "g", "y", "Y") else "r"
        for char in current_state
    )


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_video_requests(csv_path):
    """Create one request per verified ambulance track, not per video frame."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Stage 5 video lane CSV not found: {csv_path}"
        )

    required = {
        "time_s",
        "track_id",
        "class_name",
        "identified_lane",
        "verification_status",
    }

    requests_by_track = {}

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Video lane CSV is missing columns: {sorted(missing)}"
            )

        for row in reader:
            # Only ambulance rows are eligible. This excludes the
            # inconsistent police-class row on verified track 33.
            if row["class_name"].strip().lower() != "ambulance":
                continue

            if row["verification_status"].strip() != "TRACK_VERIFIED":
                continue

            video_lane = row["identified_lane"].strip()
            if video_lane not in VIDEO_LANE_TO_SUMO:
                continue

            track_id = str(row["track_id"]).strip()
            video_time = float(row["time_s"])

            if track_id not in requests_by_track:
                requests_by_track[track_id] = {
                    "video_track_id": track_id,
                    "video_event_time_s": video_time,
                    "video_lane": video_lane,
                    **VIDEO_LANE_TO_SUMO[video_lane],
                }
            else:
                requests_by_track[track_id]["video_event_time_s"] = min(
                    requests_by_track[track_id]["video_event_time_s"],
                    video_time,
                )

    requests = sorted(
        requests_by_track.values(),
        key=lambda item: item["video_event_time_s"],
    )

    if not requests:
        raise RuntimeError(
            "No verified ambulance video requests found in the Stage 5 CSV."
        )

    return requests


# ==========================================================
# MAIN SIMULATION
# ==========================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"SUMO config not found: {CONFIG_FILE}")

    video_requests = load_video_requests(VIDEO_REQUEST_CSV)

    print("\nVIDEO REQUESTS LOADED")
    print("=" * 60)
    for request in video_requests:
        print(
            f"Track {request['video_track_id']} | "
            f"video_time={request['video_event_time_s']:.4f}s | "
            f"{request['video_lane']} -> {request['sumo_lane_id']} | "
            f"TLS={request['tls_id']} link={request['tls_link_index']}"
        )
        print("Mapping:", request["mapping_status"])

    sumo_binary = find_sumo_binary()
    command = [
        sumo_binary,
        "-c", str(CONFIG_FILE),
        "--end", str(MAX_SIMULATION_TIME),
        "--no-step-log", "true",
    ]

    event_rows = []
    trace_rows = []
    request_order = []
    served_order = []
    arrival_times = {}
    grant_times = {}

    queue = deque()
    registered_video_tracks = set()
    used_sumo_vehicles = set()

    active_vehicle = None
    active_link = None
    active_lane = None
    active_video_track = None

    stage = "NORMAL"
    stage_end_time = None

    saved_program = None
    saved_phase = None
    saved_phase_remaining = None

    def log_event(time_s, event, vehicle_id="", details=""):
        event_rows.append({
            "time_s": round(float(time_s), 2),
            "event": event,
            "vehicle_id": vehicle_id,
            "details": details,
        })
        print(
            f"[{time_s:6.1f}s] {event:34s} "
            f"{vehicle_id} {details}"
        )

    def set_all_red(number_of_links):
        traci.trafficlight.setRedYellowGreenState(
            TLS_ID, "r" * number_of_links
        )

    def restore_normal_program(time_s):
        nonlocal stage

        if saved_program is not None:
            traci.trafficlight.setProgram(TLS_ID, saved_program)

            if saved_phase is not None:
                traci.trafficlight.setPhase(TLS_ID, saved_phase)

            if saved_phase_remaining is not None:
                traci.trafficlight.setPhaseDuration(
                    TLS_ID, saved_phase_remaining
                )

        stage = "NORMAL"
        log_event(
            time_s,
            "normal_program_restored",
            details=f"program={saved_program}",
        )

    def find_matching_sumo_ambulance(sumo_lane_id):
        """Return the first unused actual SUMO ambulance on the mapped lane."""
        candidates = []

        for vehicle_id in sorted(traci.vehicle.getIDList()):
            if vehicle_id in used_sumo_vehicles:
                continue
            if not is_ambulance(vehicle_id):
                continue

            try:
                lane_id = traci.vehicle.getLaneID(vehicle_id)
                road_id = traci.vehicle.getRoadID(vehicle_id)
            except traci.TraCIException:
                continue

            if lane_id == sumo_lane_id and road_id == "N_C":
                candidates.append(vehicle_id)

        return candidates[0] if candidates else None

    try:
        print("\nStarting VIDEO-DRIVEN SUMO FCFS simulation...")
        traci.start(command)

        initial_state = traci.trafficlight.getRedYellowGreenState(TLS_ID)
        number_of_links = len(initial_state)

        required_link = max(
            request["tls_link_index"] for request in video_requests
        )
        if number_of_links <= required_link:
            raise RuntimeError(
                f"Traffic light has {number_of_links} links; "
                f"link {required_link} is required."
            )

        print("SUMO started successfully.")
        print("Traffic light:", TLS_ID)
        print("Initial signal:", initial_state)
        print("Video-driven mode: enabled")
        print("Fixed video/SUMO time offset: NOT USED")

        while (
            traci.simulation.getTime() < MAX_SIMULATION_TIME
            and traci.simulation.getMinExpectedNumber() > 0
        ):
            traci.simulationStep()
            current_time = traci.simulation.getTime()
            current_ids = set(traci.vehicle.getIDList())

            # --------------------------------------------------
            # 1. VIDEO REQUEST -> MATCH ACTUAL SUMO AMBULANCE
            # --------------------------------------------------
            for request in video_requests:
                track_id = request["video_track_id"]

                if track_id in registered_video_tracks:
                    continue

                # Video timestamps are relative to the start of the clip.
                # Once the video event has occurred, wait for an actual
                # SUMO ambulance to appear on the mapped approach lane.
                if current_time < request["video_event_time_s"]:
                    continue

                sumo_vehicle_id = find_matching_sumo_ambulance(
                    request["sumo_lane_id"]
                )

                if sumo_vehicle_id is None:
                    continue

                vehicle_id = sumo_vehicle_id
                lane_id = traci.vehicle.getLaneID(vehicle_id)
                link_index = request["tls_link_index"]

                traci.vehicle.setLaneChangeMode(vehicle_id, 0)

                speed_m_s = traci.vehicle.getSpeed(vehicle_id)
                lane_position = traci.vehicle.getLanePosition(vehicle_id)
                lane_length = traci.lane.getLength(lane_id)
                distance_m = max(0.0, lane_length - lane_position)
                eta_s = calculate_eta(distance_m, speed_m_s)

                queue.append({
                    "vehicle_id": vehicle_id,
                    "link_index": link_index,
                    "lane_id": lane_id,
                    "speed_m_s": round(speed_m_s, 3),
                    "distance_m": round(distance_m, 2),
                    "eta_s": round(eta_s, 2) if eta_s is not None else None,
                    "video_track_id": track_id,
                    "video_event_time_s": request["video_event_time_s"],
                })

                registered_video_tracks.add(track_id)
                used_sumo_vehicles.add(vehicle_id)
                arrival_times[vehicle_id] = current_time
                request_order.append(vehicle_id)

                log_event(
                    current_time,
                    "video_emergency_request_registered",
                    vehicle_id,
                    (
                        f"video_track={track_id}, "
                        f"video_event_time={request['video_event_time_s']:.4f}s, "
                        f"lane={lane_id}, link={link_index}, "
                        f"speed={speed_m_s:.2f}m/s, "
                        f"distance={distance_m:.2f}m, "
                        f"ETA={eta_s if eta_s is not None else 'N/A'}s, "
                        f"mapping={request['mapping_status']}"
                    ),
                )

            # --------------------------------------------------
            # 2. START PRIORITY TRANSITION
            # --------------------------------------------------
            if stage == "NORMAL" and queue:
                next_request = queue.popleft()

                active_vehicle = next_request["vehicle_id"]
                active_link = next_request["link_index"]
                active_lane = next_request["lane_id"]
                active_video_track = next_request["video_track_id"]

                saved_program = traci.trafficlight.getProgram(TLS_ID)
                saved_phase = traci.trafficlight.getPhase(TLS_ID)
                saved_phase_remaining = max(
                    1.0,
                    traci.trafficlight.getNextSwitch(TLS_ID) - current_time,
                )

                current_state = traci.trafficlight.getRedYellowGreenState(
                    TLS_ID
                )
                yellow_state = make_yellow_state(current_state)
                traci.trafficlight.setRedYellowGreenState(
                    TLS_ID, yellow_state
                )

                stage = "YELLOW"
                stage_end_time = current_time + YELLOW_SECONDS

                log_event(
                    current_time,
                    "yellow_transition_started",
                    active_vehicle,
                    f"video_track={active_video_track}, duration={YELLOW_SECONDS}s",
                )

            # --------------------------------------------------
            # 3. YELLOW -> ALL RED
            # --------------------------------------------------
            elif stage == "YELLOW" and current_time >= stage_end_time:
                set_all_red(number_of_links)
                stage = "ALL_RED"
                stage_end_time = current_time + ALL_RED_SECONDS

                log_event(
                    current_time,
                    "all_red_started",
                    active_vehicle or "",
                    f"all_red_duration={ALL_RED_SECONDS}s",
                )

            # --------------------------------------------------
            # 4. ALL RED -> PRIORITY GREEN
            # --------------------------------------------------
            elif stage == "ALL_RED" and current_time >= stage_end_time:
                if active_vehicle is None and queue:
                    next_request = queue.popleft()
                    active_vehicle = next_request["vehicle_id"]
                    active_link = next_request["link_index"]
                    active_lane = next_request["lane_id"]
                    active_video_track = next_request["video_track_id"]

                if active_vehicle is not None:
                    priority_state = ["r"] * number_of_links
                    priority_state[active_link] = "G"

                    traci.trafficlight.setRedYellowGreenState(
                        TLS_ID, "".join(priority_state)
                    )

                    stage = "PRIORITY_GREEN"
                    grant_times[active_vehicle] = current_time

                    log_event(
                        current_time,
                        "priority_green_granted",
                        active_vehicle,
                        (
                            f"video_track={active_video_track}, "
                            f"lane={active_lane}, link={active_link}"
                        ),
                    )
                else:
                    restore_normal_program(current_time)

            # --------------------------------------------------
            # 5. CHECK ACTUAL SUMO VEHICLE CLEARANCE
            # --------------------------------------------------
            elif stage == "PRIORITY_GREEN" and active_vehicle:
                if active_vehicle in current_ids:
                    road_id = traci.vehicle.getRoadID(active_vehicle)
                    lane_id = traci.vehicle.getLaneID(active_vehicle)

                    if road_id.startswith("C_S"):
                        served_order.append(active_vehicle)

                        log_event(
                            current_time,
                            "video_vehicle_cleared_junction",
                            active_vehicle,
                            (
                                f"video_track={active_video_track}, "
                                f"outgoing_lane={lane_id}"
                            ),
                        )

                        active_vehicle = None
                        active_link = None
                        active_lane = None
                        active_video_track = None

                        current_state = traci.trafficlight.getRedYellowGreenState(
                            TLS_ID
                        )
                        yellow_state = make_yellow_state(current_state)
                        traci.trafficlight.setRedYellowGreenState(
                            TLS_ID, yellow_state
                        )

                        stage = "YELLOW"
                        stage_end_time = current_time + YELLOW_SECONDS

                        log_event(
                            current_time,
                            "clearance_yellow_started",
                            details=f"duration={YELLOW_SECONDS}s",
                        )
                else:
                    log_event(
                        current_time,
                        "ERROR_vehicle_disappeared_before_clearance",
                        active_vehicle,
                        f"video_track={active_video_track}",
                    )

                    active_vehicle = None
                    active_link = None
                    active_lane = None
                    active_video_track = None

                    set_all_red(number_of_links)
                    stage = "ALL_RED"
                    stage_end_time = current_time + ALL_RED_SECONDS

            # --------------------------------------------------
            # 6. DISTANCE, SPEED AND ETA TRACE
            # --------------------------------------------------
            signal_state = traci.trafficlight.getRedYellowGreenState(TLS_ID)

            for vehicle_id in sorted(current_ids):
                if vehicle_id not in used_sumo_vehicles:
                    continue

                road_id = traci.vehicle.getRoadID(vehicle_id)
                lane_id = traci.vehicle.getLaneID(vehicle_id)
                speed_m_s = traci.vehicle.getSpeed(vehicle_id)

                distance_m = None
                eta_s = None

                if road_id == "N_C":
                    lane_position = traci.vehicle.getLanePosition(vehicle_id)
                    lane_length = traci.lane.getLength(lane_id)
                    distance_m = max(0.0, lane_length - lane_position)
                    eta_s = calculate_eta(distance_m, speed_m_s)

                trace_rows.append({
                    "time_s": round(float(current_time), 2),
                    "vehicle_id": vehicle_id,
                    "road_id": road_id,
                    "lane_id": lane_id,
                    "speed_m_s": round(speed_m_s, 3),
                    "distance_to_junction_m": (
                        round(distance_m, 2) if distance_m is not None else None
                    ),
                    "eta_to_junction_s": (
                        round(eta_s, 2) if eta_s is not None else None
                    ),
                    "active_vehicle": active_vehicle or "",
                    "active_video_track": active_video_track or "",
                    "controller_stage": stage,
                    "signal_state": signal_state,
                    "waiting_queue": "|".join(
                        item["vehicle_id"] for item in queue
                    ),
                })

        # --------------------------------------------------
        # 7. FINAL RESULTS
        # --------------------------------------------------
        simulation_end = traci.simulation.getTime()

        fcfs_success = (
            len(request_order) > 0
            and request_order == served_order
            and len(served_order) == len(request_order)
        )

        summary = {
            "mode": "VIDEO_DRIVEN_SUMO_FCFS",
            "simulation_end_time_s": simulation_end,
            "video_request_csv": str(VIDEO_REQUEST_CSV),
            "video_tracks_loaded": [
                request["video_track_id"] for request in video_requests
            ],
            "video_tracks_registered": sorted(registered_video_tracks),
            "requested_order": request_order,
            "served_order": served_order,
            "arrival_times_s": arrival_times,
            "green_grant_times_s": grant_times,
            "fcfs_order_success": fcfs_success,
            "all_requested_vehicles_served": (
                len(served_order) == len(request_order)
            ),
            "controller_final_stage": stage,
            "video_sumo_time_offset": None,
            "mapping_status": "PROVISIONAL_SIMULATION_MAPPING",
            "note": (
                "Video event time is used as a readiness threshold. "
                "SUMO request registration waits for an actual ambulance "
                "on the mapped SUMO lane. No fixed clock offset is assumed."
            ),
        }

        write_csv(
            OUTPUT_DIR / "fcfs_event_log.csv",
            event_rows,
            ["time_s", "event", "vehicle_id", "details"],
        )

        write_csv(
            OUTPUT_DIR / "fcfs_vehicle_trace.csv",
            trace_rows,
            [
                "time_s",
                "vehicle_id",
                "road_id",
                "lane_id",
                "speed_m_s",
                "distance_to_junction_m",
                "eta_to_junction_s",
                "active_vehicle",
                "active_video_track",
                "controller_stage",
                "signal_state",
                "waiting_queue",
            ],
        )

        with (OUTPUT_DIR / "fcfs_summary.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(summary, file, indent=4)

        print("\n========== VIDEO-DRIVEN FCFS SUMMARY ==========")
        print(json.dumps(summary, indent=4))
        print("\nOutput folder:", OUTPUT_DIR)

    finally:
        traci.close()


if __name__ == "__main__":
    main()
