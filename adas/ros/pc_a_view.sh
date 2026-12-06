#!/bin/bash
# PC A (inside WSL Ubuntu-24.04): SSH tunnel to PC B + live node + RViz. Close RViz to stop everything.
# Usage: pc_a_view.sh [recording.bin]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
export ROS_DOMAIN_ID=42 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST FASTDDS_BUILTIN_TRANSPORTS=UDPv4
set +u; source /opt/ros/jazzy/setup.bash; set -u
trap 'kill -INT $(jobs -p) 2>/dev/null; wait' EXIT
python3 "$HERE/live_node.py" ${1:+--record "$1"} & N=$!
# ssh.exe: the key is on the Windows side, and Windows localhost reaches WSL localhost
ssh.exe -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=10 \
    -R 127.0.0.1:5600:127.0.0.1:5600 tg@192.168.110.104 </dev/null & T=$!
sleep 4
kill -0 $N && kill -0 $T || { echo "node or tunnel failed"; exit 1; }
"$HERE/start_rviz.sh"
