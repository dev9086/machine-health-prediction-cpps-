#!/usr/bin/env bash
set -e

DB_PATH="${1:-/mnt/c/Users/asus/OneDrive/Desktop/cpps 1/ROS2-Machine-Temperature-Monitor/data/machine_telemetry.db}"
mkdir -p "$(dirname "$DB_PATH")"

cd "$HOME/ros2_ws"
source /opt/ros/lyrical/setup.bash
source install/setup.bash

export PYTHONPATH="$HOME/ros2_ml_venv/lib/python3.14/site-packages:${PYTHONPATH:-}"

echo "============================================================"
echo " ROS 2 Virtual ESP32 Hardware & AI Backend Running"
echo " Mode: Hardware-Free Virtual ESP32 (serial_port:=virtual)"
echo " Shared DB: $DB_PATH"
echo " Press Ctrl+C in this window to stop."
echo "============================================================"

exec ros2 launch machine_temperature_monitor hardware_system.launch.py \
  serial_port:=virtual \
  launch_dashboard:=false \
  "db_path:=$DB_PATH"
