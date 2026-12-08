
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

CONFIG_FILE = ROOT / "outputs/red_light_test/emergency_priority_fcfs_test.sumocfg"
OUTPUT_DIR = ROOT / "outputs/red_light_test/traci_fcfs_results"

TLS_ID = "center"
MAX_SIMULATION_TIME = 180

YELLOW_SECONDS = 3
ALL_RED_SECONDS = 2

# Confirmed from network.net.xml:
# N_C_0 -> C_S_0 = link 1
# N_C_1 -> C_S_1 = link 2

LANE_TO_LINK = {
    0: 1,
    1: 2,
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


def get_priority_link(vehicle_id):

    lane_id = traci.vehicle.getLaneID(vehicle_id)
    edge_id = traci.vehicle.getRoadID(vehicle_id)
    lane_index = traci.vehicle.getLaneIndex(vehicle_id)

    if edge_id != "N_C":
        raise ValueError(
            f"{vehicle_id} was detected on {edge_id}, "
            "not on the expected approach edge N_C."
        )

    if lane_index not in LANE_TO_LINK:
        raise ValueError(
            f"Unexpected lane index {lane_index} for {vehicle_id}."
        )

    return LANE_TO_LINK[lane_index], lane_id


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


# ==========================================================
# MAIN SIMULATION
# ==========================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"SUMO config not found: {CONFIG_FILE}"
        )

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

    detected_vehicles = set()
    queue = deque()

    active_vehicle = None
    active_link = None
    active_lane = None

    stage = "NORMAL"
    stage_end_time = None

    saved_program = None
    saved_phase = None
    saved_phase_remaining = None

    # ------------------------------------------------------
    # EVENT LOGGER
    # ------------------------------------------------------

    def log_event(time_s, event, vehicle_id="", details=""):

        event_rows.append({
            "time_s": round(float(time_s), 2),
            "event": event,
            "vehicle_id": vehicle_id,
            "details": details,
        })

        print(
            f"[{time_s:6.1f}s] {event:28s} "
            f"{vehicle_id} {details}"
        )

    # ------------------------------------------------------
    # ALL RED SIGNAL
    # ------------------------------------------------------

    def set_all_red(number_of_links):

        traci.trafficlight.setRedYellowGreenState(
            TLS_ID,
            "r" * number_of_links
        )

    # ------------------------------------------------------
    # RESTORE NORMAL SIGNAL PROGRAM
    # ------------------------------------------------------

    def restore_normal_program(time_s):

        nonlocal stage

        if saved_program is not None:

            traci.trafficlight.setProgram(
                TLS_ID,
                saved_program
            )

            if saved_phase is not None:

                traci.trafficlight.setPhase(
                    TLS_ID,
                    saved_phase
                )

            if saved_phase_remaining is not None:

                traci.trafficlight.setPhaseDuration(
                    TLS_ID,
                    saved_phase_remaining
                )

        stage = "NORMAL"

        log_event(
            time_s,
            "normal_program_restored",
            details=f"program={saved_program}",
        )

    # ======================================================
    # START SIMULATION
    # ======================================================

    try:

        print("Starting SUMO FCFS TraCI simulation...")

        traci.start(command)

        initial_state = (
            traci.trafficlight.getRedYellowGreenState(TLS_ID)
        )

        number_of_links = len(initial_state)

        if number_of_links <= max(LANE_TO_LINK.values()):

            raise RuntimeError(
                f"Traffic light has only {number_of_links} links. "
                "Expected link indices 1 and 2."
            )

        print("SUMO started successfully.")
        print("Traffic light:", TLS_ID)
        print("Controlled links:", number_of_links)
        print("Initial signal:", initial_state)

        # ==================================================
        # SIMULATION LOOP
        # ==================================================

        while (
            traci.simulation.getTime() < MAX_SIMULATION_TIME
            and traci.simulation.getMinExpectedNumber() > 0
        ):

            traci.simulationStep()

            current_time = traci.simulation.getTime()

            current_ids = set(traci.vehicle.getIDList())

            # ==============================================
            # 1. DETECT AND REGISTER EMERGENCY VEHICLES
            # ==============================================

            for vehicle_id in sorted(current_ids):

                if (
                    vehicle_id not in detected_vehicles
                    and is_emergency_vehicle(vehicle_id)
                ):

                    link_index, lane_id = get_priority_link(
                        vehicle_id
                    )

                    # Simulation-only lane-change restriction
                    traci.vehicle.setLaneChangeMode(
                        vehicle_id,
                        0
                    )

                    detected_vehicles.add(vehicle_id)

                    arrival_times[vehicle_id] = current_time

                    # --------------------------------------
                    # STAGE 7.3: DISTANCE, SPEED AND ETA
                    # AT EMERGENCY REQUEST REGISTRATION
                    # --------------------------------------

                    speed_m_s = traci.vehicle.getSpeed(
                        vehicle_id
                    )

                    lane_position = traci.vehicle.getLanePosition(
                        vehicle_id
                    )

                    lane_length = traci.lane.getLength(
                        lane_id
                    )

                    distance_m = max(
                        0.0,
                        lane_length - lane_position
                    )

                    eta_s = calculate_eta(
                        distance_m,
                        speed_m_s
                    )

                    # Store metadata without changing
                    # the original FCFS queue order.

                    queue.append({
                        "vehicle_id": vehicle_id,
                        "link_index": link_index,
                        "lane_id": lane_id,
                        "speed_m_s": round(speed_m_s, 3),
                        "distance_m": round(distance_m, 2),
                        "eta_s": (
                            round(eta_s, 2)
                            if eta_s is not None
                            else None
                        ),
                    })

                    request_order.append(vehicle_id)

                    log_event(
                        current_time,
                        "emergency_request_registered",
                        vehicle_id,
                        (
                            f"lane={lane_id}, link={link_index}, "
                            f"speed={speed_m_s:.2f}m/s, "
                            f"distance={distance_m:.2f}m, "
                            f"ETA={eta_s if eta_s is not None else 'N/A'}s"
                        ),
                    )

            # ==============================================
            # 2. START PRIORITY TRANSITION
            # ==============================================

            if stage == "NORMAL" and queue:

                next_request = queue.popleft()

                active_vehicle = next_request["vehicle_id"]
                active_link = next_request["link_index"]
                active_lane = next_request["lane_id"]

                saved_program = traci.trafficlight.getProgram(
                    TLS_ID
                )

                saved_phase = traci.trafficlight.getPhase(
                    TLS_ID
                )

                saved_phase_remaining = max(
                    1.0,
                    traci.trafficlight.getNextSwitch(TLS_ID)
                    - current_time,
                )

                current_state = (
                    traci.trafficlight.getRedYellowGreenState(
                        TLS_ID
                    )
                )

                yellow_state = make_yellow_state(current_state)

                traci.trafficlight.setRedYellowGreenState(
                    TLS_ID,
                    yellow_state
                )

                stage = "YELLOW"
                stage_end_time = current_time + YELLOW_SECONDS

                log_event(
                    current_time,
                    "yellow_transition_started",
                    active_vehicle,
                    f"yellow_duration={YELLOW_SECONDS}s",
                )

            # ==============================================
            # 3. YELLOW -> ALL RED
            # ==============================================

            elif (
                stage == "YELLOW"
                and current_time >= stage_end_time
            ):

                set_all_red(number_of_links)

                stage = "ALL_RED"
                stage_end_time = current_time + ALL_RED_SECONDS

                log_event(
                    current_time,
                    "all_red_started",
                    active_vehicle or "",
                    f"all_red_duration={ALL_RED_SECONDS}s",
                )

            # ==============================================
            # 4. ALL RED -> FCFS PRIORITY GREEN
            # ==============================================

            elif (
                stage == "ALL_RED"
                and current_time >= stage_end_time
            ):

                if active_vehicle is None and queue:

                    next_request = queue.popleft()

                    active_vehicle = next_request["vehicle_id"]
                    active_link = next_request["link_index"]
                    active_lane = next_request["lane_id"]

                if active_vehicle is not None:

                    priority_state = ["r"] * number_of_links

                    priority_state[active_link] = "G"

                    traci.trafficlight.setRedYellowGreenState(
                        TLS_ID,
                        "".join(priority_state)
                    )

                    stage = "PRIORITY_GREEN"

                    grant_times[active_vehicle] = current_time

                    log_event(
                        current_time,
                        "priority_green_granted",
                        active_vehicle,
                        f"lane={active_lane}, link={active_link}",
                    )

                else:

                    restore_normal_program(current_time)

            # ==============================================
            # 5. CHECK EMERGENCY VEHICLE CLEARANCE
            # ==============================================

            elif (
                stage == "PRIORITY_GREEN"
                and active_vehicle
            ):

                if active_vehicle in current_ids:

                    road_id = traci.vehicle.getRoadID(
                        active_vehicle
                    )

                    lane_id = traci.vehicle.getLaneID(
                        active_vehicle
                    )

                    if road_id.startswith("C_S"):

                        served_order.append(active_vehicle)

                        log_event(
                            current_time,
                            "vehicle_cleared_junction",
                            active_vehicle,
                            f"outgoing_lane={lane_id}",
                        )

                        active_vehicle = None
                        active_link = None
                        active_lane = None

                        current_state = (
                            traci.trafficlight.getRedYellowGreenState(
                                TLS_ID
                            )
                        )

                        yellow_state = make_yellow_state(
                            current_state
                        )

                        traci.trafficlight.setRedYellowGreenState(
                            TLS_ID,
                            yellow_state
                        )

                        stage = "YELLOW"

                        stage_end_time = (
                            current_time + YELLOW_SECONDS
                        )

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
                    )

                    # Do not falsely count this vehicle as served.

                    active_vehicle = None
                    active_link = None
                    active_lane = None

                    set_all_red(number_of_links)

                    stage = "ALL_RED"

                    stage_end_time = (
                        current_time + ALL_RED_SECONDS
                    )

            # ==============================================
            # 6. DISTANCE, SPEED AND ETA RECORDING
            # ==============================================

            signal_state = (
                traci.trafficlight.getRedYellowGreenState(
                    TLS_ID
                )
            )

            for vehicle_id in sorted(current_ids):

                if vehicle_id in detected_vehicles:

                    road_id = traci.vehicle.getRoadID(
                        vehicle_id
                    )

                    lane_id = traci.vehicle.getLaneID(
                        vehicle_id
                    )

                    speed_m_s = traci.vehicle.getSpeed(
                        vehicle_id
                    )

                    distance_m = None
                    eta_s = None

                    # Metric distance on the North approach only.
                    if road_id == "N_C":

                        lane_position = (
                            traci.vehicle.getLanePosition(
                                vehicle_id
                            )
                        )

                        lane_length = traci.lane.getLength(
                            lane_id
                        )

                        distance_m = max(
                            0.0,
                            lane_length - lane_position
                        )

                        eta_s = calculate_eta(
                            distance_m,
                            speed_m_s
                        )

                    trace_rows.append({

                        "time_s": round(
                            float(current_time), 2
                        ),

                        "vehicle_id": vehicle_id,
                        "road_id": road_id,
                        "lane_id": lane_id,

                        "speed_m_s": round(
                            speed_m_s, 3
                        ),

                        "distance_to_junction_m": (
                            round(distance_m, 2)
                            if distance_m is not None
                            else None
                        ),

                        "eta_to_junction_s": (
                            round(eta_s, 2)
                            if eta_s is not None
                            else None
                        ),

                        "active_vehicle": active_vehicle or "",
                        "controller_stage": stage,
                        "signal_state": signal_state,

                        "waiting_queue": "|".join(
                            item["vehicle_id"]
                            for item in queue
                        ),
                    })

        # ==================================================
        # 7. FINAL RESULTS
        # ==================================================

        simulation_end = traci.simulation.getTime()

        fcfs_success = (
            len(request_order) > 0
            and request_order == served_order
            and len(served_order) == len(request_order)
        )

        second_vehicle_waited = None

        if len(request_order) >= 2:

            second_vehicle = request_order[1]

            if second_vehicle in grant_times:

                second_vehicle_waited = (
                    grant_times[second_vehicle]
                    > arrival_times[second_vehicle]
                )

        summary = {

            "simulation_end_time_s": simulation_end,

            "requested_order": request_order,

            "served_order": served_order,

            "arrival_times_s": arrival_times,

            "green_grant_times_s": grant_times,

            "fcfs_order_success": fcfs_success,

            "second_ambulance_waited": second_vehicle_waited,

            "all_requested_vehicles_served": (
                len(served_order) == len(request_order)
            ),

            "controller_final_stage": stage,
        }

        # ==============================================
        # SAVE EVENT LOG
        # ==============================================

        write_csv(
            OUTPUT_DIR / "fcfs_event_log.csv",
            event_rows,
            [
                "time_s",
                "event",
                "vehicle_id",
                "details",
            ],
        )

        # ==============================================
        # SAVE VEHICLE TRACE
        # ==============================================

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
                "controller_stage",
                "signal_state",
                "waiting_queue",
            ],
        )

        # ==============================================
        # SAVE SUMMARY
        # ==============================================

        with (
            OUTPUT_DIR / "fcfs_summary.json"
        ).open("w", encoding="utf-8") as file:

            json.dump(
                summary,
                file,
                indent=4
            )

        print("\n========== FCFS SIMULATION SUMMARY ==========")

        print(
            json.dumps(
                summary,
                indent=4
            )
        )

        print("\nOutput folder:", OUTPUT_DIR)

    finally:

        traci.close()


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
