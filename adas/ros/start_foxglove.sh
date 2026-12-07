#!/usr/bin/env bash
# Start ROS 2 live_node + Foxglove WebSocket Bridge (ws://localhost:8765)
# Then open Foxglove Studio -> Open connection -> Foxglove WebSocket -> ws://localhost:8765
# Import layout: adas/ros/foxglove/adas_specialist_layout.json
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4

set +u
source /opt/ros/jazzy/setup.bash
set -u

PORT="${FOXGLOVE_PORT:-8765}"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

python3 "$HERE/live_node.py" >/tmp/foxglove_live_node.log 2>&1 &
NODE_PID=$!

/opt/ros/jazzy/lib/foxglove_bridge/foxglove_bridge \
    --ros-args \
    -p port:="$PORT" \
    -p address:=0.0.0.0 \
    -p send_buffer_limit:=20000000 \
    >/tmp/foxglove_bridge.log 2>&1 &
BRIDGE_PID=$!

echo "Started ADAS live_node (PID $NODE_PID, TCP :5600) + foxglove_bridge (PID $BRIDGE_PID, ws://127.0.0.1:$PORT)"
echo "Foxglove Web URL : https://app.foxglove.dev/?ds=foxglove-websocket&ds.url=ws://localhost:$PORT"
echo "Specialist Layout: $HERE/foxglove/adas_specialist_layout.json"
wait
