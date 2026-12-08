# AI-Based Emergency Vehicle Priority Traffic System

## Project status

This student prototype includes a SUMO four-way intersection, simulated vehicle ground truth, a reusable video-to-detection baseline, distance calculations, route/lane-aware offline priority logic, and a software-only signal state machine. The video detector and offline ground-truth pipeline are separate validated stages; emergency-vehicle classification and SUMO TraCI traffic-light actuation are still pending. No public traffic signals are controlled.

## Project structure

- `project_setup.ipynb` — prepare/validate the SUMO scenario and export ground-truth data.
- `src/video_input.ipynb` — inspect the recorded SUMO video.
- `src/vehicle_detector.ipynb` — run YOLO tracking across a video and save object-level detections plus an annotated MP4.
- `src/video_detection.py` — reusable video detection/tracking module; emergency priority is deliberately disabled for these generic COCO detections.
- `src/distance_measurement.ipynb` — calculate and compare distance metrics.
- `src/priority_dispatch.ipynb` — apply the prototype emergency-priority threshold.
- `src/signal_simulator.ipynb` — simulate signal-state transitions in Python only.
- `src/emergency_classifier.ipynb` — planned classifier module.
- `src/evaluation.ipynb` — planned evaluation module.
- `data/sumo_scenarios/` — SUMO network, routes, configuration, statistics, and ground-truth CSV.
- `data/generated_videos/` — recorded SUMO screen video.
- `yolov8n.pt` — pretrained YOLOv8 nano weights.

## Integrated pipeline

The current integrated offline pipeline is in `src/emergency_pipeline.py`; the Jupyter entry point is `src/integrated_pipeline.ipynb`. It validates the ground-truth CSV and SUMO network/routes, calculates distance to the center junction, uses each vehicle's incoming route edge plus SUMO internal lanes to decide whether an emergency vehicle is approaching/clearing the junction, runs the software-only signal state machine, and writes three files under `outputs/`.

Run from the project root:

```bash
python src/emergency_pipeline.py
python -m unittest discover -s tests -t . -v
```

In Anaconda Prompt, activate the environment used for this project first. In Jupyter, open `src/integrated_pipeline.ipynb` and use **Kernel → Restart & Run All**. The notebook plotting cell uses Matplotlib's `plt.step` rather than the unsupported Pandas `kind="step"`.

The offline SUMO ground-truth integration is separate from the video-detection baseline. The video detector writes `outputs/video_detections.csv`, `outputs/video_detections_annotated.mp4`, and `outputs/video_detection_summary.json`. Because the bundled COCO model has no dedicated ambulance/fire-engine/police-car classes, those generic detections are explicitly marked `NOT_CLASSIFIED` and cannot activate priority. Emergency classifier training and SUMO TraCI traffic-light actuation are not implemented yet.

## Recommended notebook order

1. `project_setup.ipynb` only when rebuilding the scenario or regenerating ground truth.
2. `src/video_input.ipynb` to inspect the video.
3. `src/vehicle_detector.ipynb` to run the video detector/tracker baseline and inspect saved outputs.
4. `src/distance_measurement.ipynb` to compare distance metrics.
5. `src/priority_dispatch.ipynb` to inspect priority labels.
6. `src/signal_simulator.ipynb` to test state transitions.

Run notebooks from top to bottom. The `src` notebooks expect Jupyter's current working directory to be the `src` folder.

## Important limitations

- The current video is a SUMO screen recording; its stylized vehicles may not be detected by a pretrained real-world object detector.
- The standard COCO YOLOv8 model does not have dedicated ambulance, fire-truck, or police-car classes; do not treat a generic truck/car detection as an emergency vehicle.
- The 200 m threshold is an experimental prototype value and requires validation.
- Euclidean distance is straight-line distance, not necessarily route distance.
- Signal control is simulated in Python and is not connected to SUMO signal phases or public traffic infrastructure. Never connect this prototype to public-road signals.


## Emergency classifier integration status

`src/emergency_classifier.py` provides a guarded adapter that classifies the detected vehicle crops using a separately trained Ultralytics classification checkpoint. It rejects the bundled COCO detector as a classifier and keeps signal-controller integration disabled. The repository currently does not include a labelled emergency-vehicle classification dataset or trained classification weights, so actual emergency classification cannot be honestly reported as trained/validated yet.

Expected dataset layout for the classifier readiness audit:

```text
data/emergency_classifier_dataset/
  train/
    ambulance/
    fire_truck/
    police_car/
    normal_vehicle/
  val/
    ambulance/
    fire_truck/
    police_car/
    normal_vehicle/
```

Use real, correctly labelled images, avoid near-duplicate leakage between train/val/test, and include different lighting, viewpoints, and vehicle types. Once a classification model is trained and evaluated, place its checkpoint at `models/emergency_vehicle_classifier.pt` and use `src/emergency_classifier.ipynb`. Do not activate public-road signals.
