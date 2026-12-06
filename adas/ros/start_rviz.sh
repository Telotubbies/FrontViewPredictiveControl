#!/bin/bash
# Open RViz with adas.rviz (next to this script). Needs only /opt/ros/jazzy; no access to /home/tg.
export ROS_DOMAIN_ID=42 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST FASTDDS_BUILTIN_TRANSPORTS=UDPv4
source /opt/ros/jazzy/setup.bash
exec rviz2 -d "$(cd "$(dirname "$0")" && pwd)/adas.rviz" "$@"
