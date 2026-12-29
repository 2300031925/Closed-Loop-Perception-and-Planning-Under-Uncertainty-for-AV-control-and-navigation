# Closed-Loop Perception and Planning Under Uncertainty for Autonomous Vehicles

A modular, simulation-based autonomous-vehicle prototype that integrates multi-sensor data, perception, uncertainty estimation, motion planning, safety supervision, and simulated vehicle execution.

> **Project status:** The implemented prototype covers the sensor pipeline, perception/state estimation, planner, Safety Supervisor, and simulated vehicle execution. Full execution-feedback learning/adaptation is considered future work and should not be described as completed. This is a simulation prototype—not a road-tested or safety-certified autonomous vehicle.

## 1. Project Overview

Autonomous vehicles must make decisions using sensor observations that may be noisy, incomplete, delayed, or uncertain. This project explores a modular pipeline that combines multiple sensor streams and decision components to support safer motion decisions under uncertainty.

### Main components

- **Sensor data generation / fusion:** Camera, Radar, LiDAR, IMU, and wheel Encoder streams.
- **Perception:** Builds a local world model and estimates the vehicle/environment state.
- **Uncertainty assessment:** Evaluates sensor health, environment conditions, stochastic disturbances, and related diagnostics.
- **Motion planner:** Produces a planned motion/intent.
- **Safety Supervisor:** Reviews planner intent and may accept or override it with a safer action.
- **Vehicle execution:** Simulates vehicle state updates and actuator-command output.
- **Diagnostics / AI Corrector:** Provides diagnostic insights and recommendation-only guidance. It is not an online-trained control policy.

## 2. Architecture

```text
Camera ─┐
Radar ──┤
LiDAR ──┤
IMU ────┤──> Sensor Pipeline / Fusion ──> Perception & World Model
Encoder ┘                                      │
                                               ├──> State / Uncertainty
                                               │
                                               v
                                         Motion Planner
                                               │
                                               v
                                        Safety Supervisor
                                      (accept / override)
                                               │
                                               v
                                        Vehicle Execution
                                               │
                                               v
                                      Simulated Vehicle State

Diagnostics / AI Corrector: monitors system information and provides
recommendations; recommendation-only, not an autonomous learned controller.
```

## 3. Technology Stack

- Python 3
- ROS 2 (Jazzy assumed for the documented execution environment)
- `rclpy`
- ROS message package `std_msgs`
- JSON message payloads for selected decision interfaces
- Bash launch scripts
- Virtual environment (`.venv`) for Python dependencies

## 4. Repository Layout

The paths below reflect the project modules and launch scripts discussed/used during development. If your local repository has additional files or different filenames, update this tree to match the actual checkout.

```text
av_closed_loop/
├── sensor_data_generation/
│   ├── sensor_fusion.py
│   └── run_all_sensors.sh
├── perception/
│   ├── perception.py
│   └── uncertainty.py
├── decision_making/
│   ├── planner.py
│   └── safety_supervisor.py
├── vehicle_execution/
│   └── motion_execution.py
├── project_demo.py
├── project_demo_v2.py
├── project_demo_v3.py
├── project_demo_detailed_inspector.py
├── project_demo_detailed_inspector_headings.py
├── project_demo_routing_corrected.py
├── run_full_pipeline.sh
├── run_full_pipeline_with_dashboard.sh
├── live_pipeline_dashboard_safety_decisions.py
├── live_pipeline_dashboard_safety_decisions_no_stop.py
├── requirements.txt
└── README.md
```

## 5. Environment Requirements

### Recommended environment

- Ubuntu Linux (ROS 2 Jazzy-compatible environment)
- Python 3.12 (recommended for the referenced Jazzy environment)
- ROS 2 Jazzy
- Bash
- Git

ROS 2 is installed separately from pip. The Python `requirements.txt` does **not** install ROS 2 itself.

## 6. Installation

### Step 1 — Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd av_closed_loop
```

### Step 2 — Install ROS 2 Jazzy

Install ROS 2 Jazzy using the official ROS 2 installation instructions for your Ubuntu version.

After installation, source ROS:

```bash
source /opt/ros/jazzy/setup.bash
```

### Step 3 — Create and activate a Python virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 4 — Install Python dependencies

```bash
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5 — Make shell launch scripts executable

```bash
chmod +x run_full_pipeline.sh
chmod +x run_full_pipeline_with_dashboard.sh
chmod +x sensor_data_generation/run_all_sensors.sh
```

## 7. Launch / Run Files

> Run from the project root directory unless a command explicitly says otherwise.

### A. Full pipeline

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
./run_full_pipeline.sh
```

This is the primary pipeline launcher. It is intended to start the project modules in the integrated workflow.

### B. Full pipeline with dashboard

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
./run_full_pipeline_with_dashboard.sh
```

This launcher is intended for the pipeline plus the live monitoring dashboard, depending on the script configuration.

### C. Sensor pipeline

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
./sensor_data_generation/run_all_sensors.sh
```

### D. Vehicle execution module (standalone)

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
python3 vehicle_execution/motion_execution.py
```

The execution module uses ROS 2 topics and simulated vehicle state/actuator commands.

### E. Project demo / visualization scripts

The repository may include demo variants. Run the version present in your checkout, for example:

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
python3 project_demo.py
```

Other demo variants may be run by substituting their filename, e.g. `project_demo_v3.py` or `project_demo_detailed_inspector.py`. Confirm the script's usage and dependencies before running a particular variant.

## 8. ROS 2 Topic Interfaces

Topic names documented during development include:

| Topic | Purpose |
|---|---|
| `/sensor_fusion/camera_detections` | Camera detection stream |
| `/sensor_fusion/radar_detections` | Radar detections |
| `/sensor_fusion/lidar_detections` | LiDAR detections |
| `/sensor_fusion/imu_state` | IMU state information |
| `/sensor_fusion/encoder_state` | Wheel encoder state |
| `/perception/world_model` | Local fused world model |
| `/perception/state` | Perception/state estimate |
| `/perception/uncertainty` | Uncertainty and diagnostic information |
| `/decision/planner_intent` | Motion planner intent |
| `/decision/safe_motion` | Safety Supervisor output |
| `/vehicle/actuator_commands` | Simulated actuator commands |
| `/vehicle/state` | Simulated vehicle state |
| `/decision/execution_feedback` | Feedback interface/topic (integration status should be checked in the current code) |

Some interfaces use `std_msgs/msg/String` with JSON-encoded payloads.

## 9. Monitoring and Dashboard

The dashboard scripts are intended to display system information such as:

- Planned and executed/target vehicle speed
- Safety Supervisor acceptance or override
- Safety and uncertainty diagnostics
- Sensor health / disturbance-related indicators
- AI Corrector tracking diagnostics and recommendations

The architecture viewer and dashboard are visualization/monitoring tools. They should not be assumed to be live ROS-topic viewers unless their current implementation explicitly subscribes to those topics.

## 10. Recorded Module Evaluation Metrics

The following module-level results were recorded during development. They are **not** system-wide safety guarantees or collision-rate measurements.

| Module | Recorded result |
|---|---|
| Camera | Overall mAP@50: 0.277; car-class mAP@50: 0.819 |
| Radar | SmoothL1 loss: 1.3989; test samples: 20,685 |
| LiDAR | Accuracy: 86.34%; bounding-box loss: 0.1036 |
| IMU | SmoothL1 loss: 0.2680; test sequences: 7,083 |
| Encoder | SmoothL1 loss: 0.00127; left/right MAE: 0.0392 / 0.0421 |

Metrics are module-specific and should be interpreted using each module's evaluation method and dataset.

## 11. Troubleshooting

### ROS 2 command/module errors

```bash
source /opt/ros/jazzy/setup.bash
```

If a ROS module such as `rclpy` cannot be imported, verify that ROS 2 is installed, the correct distribution is sourced, and the Python environment is compatible.

### Python command not found

Use:

```bash
python3
```

rather than relying on `python`.

### Shell script permission error

```bash
chmod +x <script_name.sh>
```

### Running a script from the wrong directory

Return to the repository root:

```bash
cd ~/av_closed_loop
```

Then run the launcher.

### Missing Python package

Activate `.venv` and install:

```bash
pip install -r requirements.txt
```

## 12. Limitations and Scope

- Simulation-based prototype; no real vehicle deployment or road testing.
- Safety Supervisor is rule-based and should not be interpreted as a formal safety guarantee.
- Module metrics are not equivalent to end-to-end autonomous-driving performance.
- AI Corrector is recommendation/diagnostic-only; model training and autonomous adaptation are not implemented as a completed feature.
- Full closed-loop learning from planned-versus-executed trajectory feedback remains a future extension unless verified in the current repository.

## 13. Future Work

- Integrate planned-versus-executed trajectory feedback into a validated closed-loop learning process.
- Improve uncertainty calibration and degraded-mode handling.
- Conduct systematic scenario-based evaluation.
- Add reproducible experiment configurations and metrics.
- Extend testing toward real-time constraints and, where feasible, hardware-in-the-loop evaluation.

## 14. Citation / Acknowledgment

If you use this repository in academic work, cite the project title and authors as appropriate:

**Closed-Loop Perception and Planning Under Uncertainty for Autonomous Vehicles: A Modular ROS 2 Prototype**

Project team:
- Vakani V. H. S. Srikar
- Nerella Suryatarun
- Indukuri Manoj Venkat Verma

Guide: Dr. P. Lakshmi Prasanna

