# 🚨 AI-Based Emergency Vehicle Priority Traffic System

**An AI-powered intelligent traffic management system that detects emergency vehicles from roadside video and prioritizes their movement through traffic signal preemption in a SUMO simulation environment.**

<p align="center">

  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white" alt="Python"/>

  <img src="https://img.shields.io/badge/YOLOv8-Computer%20Vision-purple" alt="YOLOv8"/>

  <img src="https://img.shields.io/badge/SUMO-Traffic%20Simulation-green" alt="SUMO"/>

  <img src="https://img.shields.io/badge/Project-Research%20Prototype-orange" alt="Research Prototype"/>

</p>

## 📌 Overview

Emergency vehicles such as ambulances, fire engines, and police vehicles often experience delays at signalized intersections due to traffic congestion. These delays can affect emergency response times and create challenges for efficient urban traffic management.

The **AI-Based Emergency Vehicle Priority Traffic System** is a simulation-based research prototype designed to address this problem using computer vision and intelligent traffic signal control.

The system processes roadside video to identify emergency vehicles, verifies their detections across multiple frames, and generates a priority request for the corresponding traffic lane in the SUMO traffic simulator.

A First-Come, First-Served (FCFS) scheduling mechanism and a traffic signal state machine are used to manage priority requests and control the simulated traffic lights.

## 🎯 Project Objectives

- Detect emergency vehicles from roadside video using artificial intelligence.
- Track vehicles across multiple video frames.
- Reduce false priority requests through multi-frame detection verification.
- Associate detected emergency vehicles with the appropriate simulated traffic lane.
- Provide emergency vehicles with traffic signal priority through SUMO.
- Evaluate the proposed traffic management approach in a controlled simulation environment.

## ⚙️ System Architecture

```mermaid
flowchart TD
    A[Roadside Video Input] --> B[YOLOv8n Vehicle Detection]
    B --> C[ByteTrack Object Tracking]
    C --> D[Multi-Frame Verification]
    D --> E[Lane Mapping]
    E --> F[Priority Request Registration]
    F --> G[FCFS Scheduling]
    G --> H[Traffic Signal State Machine]
    H --> I[SUMO Traffic Simulation]
    I --> J[Priority Green Signal]
```

## 🔍 How It Works

### 1. Emergency Vehicle Detection

The system uses a custom fine-tuned YOLOv8n object detection model to identify vehicles and other relevant objects in the input video.

### 2. Object Tracking

ByteTrack maintains vehicle identities across consecutive frames, allowing the system to track detected vehicles over time.

### 3. Detection Verification

A multi-frame verification rule requires an emergency vehicle detection to appear in at least three frames with a confidence threshold of 0.40.

This helps reduce false detections before generating a priority request.

### 4. Lane Mapping

A Region of Interest (ROI)-based mapping approach associates a verified emergency vehicle with a predefined traffic approach, lane, and traffic-light link in SUMO.

### 5. Priority Request Scheduling

The system registers verified emergency vehicle requests and uses an FCFS scheduling mechanism to determine their service order.

### 6. Traffic Signal Preemption

A TraCI-controlled state machine manages the traffic signal transition through the following stages:

- Yellow transition
- All-red clearance
- Priority green
- Clearance period
- Return to the normal signal program

This enables the simulation to provide a priority green signal to the requested emergency vehicle approach.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8n | Emergency vehicle detection |
| ByteTrack | Object tracking |
| SUMO | Microscopic traffic simulation |
| TraCI | Communication and traffic signal control |
| OpenCV | Video processing |
| Pandas | Data processing and analysis |
| Google Colab | Development and execution environment |

## 📊 Experimental Setup and Results

The prototype was evaluated using a roadside video input and a SUMO traffic simulation scenario.

| Parameter | Experimental Value |
|---|---|
| Input video | 463 frames |
| Video resolution | 960 × 540 |
| Detection model | Custom fine-tuned YOLOv8n |
| Validation mAP@0.5 | 0.372 |
| Detection confidence threshold | 0.40 |
| Verification requirement | At least 3 frames |
| Candidate tracks | 4 |
| Verified emergency vehicle tracks | 1 |
| Registered priority requests | 1 |
| Emergency vehicles served | 1 |
| FCFS scheduling result | Successful |

### Key Findings

- One of the four candidate tracks was verified as an emergency vehicle.
- The verified emergency vehicle was successfully registered for a traffic priority request.
- The simulation served the registered emergency vehicle in FCFS order.
- The traffic controller returned to its normal operating stage after the priority sequence.
- The automated test suite completed successfully with 15 passing tests.

**Note:** These results describe the tested simulation scenario and should not be interpreted as real-world deployment results or proof of improved emergency response times.

## 📁 Project Structure

```text
AI-Emergency-Vehicle-Priority-Traffic-System/
│
├── AI_Emergency_Traffic_Colab.ipynb
├── README.md
├── requirements.txt
│
├── src/
│   ├── detection/
│   ├── tracking/
│   └── traffic_control/
│
├── data/
│   └── sample_data/
│
├── sumo_scenarios/
│   ├── network.net.xml
│   ├── traffic_fcfs_test.rou.xml
│   └── simulation.sumocfg
│
├── outputs/
│   ├── detection/
│   ├── lane_mapping/
│   └── simulation/
│
└── tests/
```

*The structure above is illustrative. Use the actual directory names and files from your project ZIP when organizing the repository.*

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or a compatible Python environment
- Google Colab or Jupyter Notebook
- SUMO traffic simulator
- Required Python dependencies
- Project dataset and model weights

### Run in Google Colab

1. Download or clone this repository.
2. Open `AI_Emergency_Traffic_Colab.ipynb` in Google Colab.
3. Upload or extract the required project files.
4. Install the dependencies specified in the project.
5. Configure SUMO and verify the simulation file paths.
6. Execute the notebook cells in the specified order.
7. Review the detection, lane mapping, and simulation outputs.

For the original execution environment, refer to the notebook and the project configuration files for the exact setup and dependency versions.

## 📈 Applications

The proposed approach may be useful as a research foundation for:

- Intelligent transportation systems
- Emergency vehicle prioritization
- AI-based traffic management
- Smart city traffic simulation
- Computer vision applications in urban mobility

## 🔮 Future Scope

- Integrate real-time roadside camera streams.
- Improve emergency vehicle detection accuracy with a larger and more diverse dataset.
- Expand lane mapping to more complex road networks.
- Evaluate the system under different traffic densities and emergency vehicle arrival patterns.
- Investigate integration with connected vehicle and intelligent traffic signal infrastructure.
- Conduct further validation before considering real-world deployment.

## ⚠️ Limitations

This project is a research and educational prototype.

The traffic signal control is evaluated in a SUMO simulation environment. The current implementation does not directly control real-world traffic signals or guarantee safe operation at actual road intersections.

The detection model and lane mapping approach require further evaluation under real-world conditions, including different weather, lighting, camera angles, and traffic scenarios.

## 👨‍💻 Project Credits

**Project Developed By:** Himanshu Upadhyay

**Under the Guidance of:** [Mr. Aniket Sharma]

This project was developed as part of a research and educational initiative under the guidance and mentorship of [Mr. Aniket Sharma].

The project focuses on AI-based emergency vehicle detection and traffic signal prioritization using YOLOv8, ByteTrack, and SUMO simulation.



## 📄 License

This project is intended for research and educational purposes. A license should be added to the repository if you intend to allow others to reuse, modify, or distribute the source code.

---

⭐ If you find this project interesting, consider starring the repository.

