#!/bin/bash

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

source /opt/ros/jazzy/setup.bash
source .venv/bin/activate

echo "========================================"
echo " Starting all 5 sensor ROS 2 nodes"
echo "========================================"

PIDS=()

cleanup() {
    echo
    echo "Stopping all sensor nodes..."

    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    wait 2>/dev/null || true

    echo "All sensor nodes stopped."
}

trap cleanup INT TERM EXIT

python3 sensor_data_generation/camera.py --mode ros &
PIDS+=($!)
echo "Camera started."

python3 sensor_data_generation/radar.py --mode ros &
PIDS+=($!)
echo "Radar started."

python3 sensor_data_generation/lidar.py --mode ros &
PIDS+=($!)
echo "LiDAR started."

python3 sensor_data_generation/imu.py --mode ros &
PIDS+=($!)
echo "IMU started."

python3 sensor_data_generation/encoder.py --mode ros &
PIDS+=($!)
echo "Encoder started."

echo
echo "========================================"
echo " All 5 sensors are running concurrently"
echo " Press Ctrl+C to stop all sensors"
echo "========================================"

wait
