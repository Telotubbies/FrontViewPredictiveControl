#!/bin/bash
# PC B: start CARLA off-screen, drive with --live into the tunnel of pc_a_view.sh, stop CARLA again.
# Usage: pc_b_run.sh OUT_DIR [run_carla arguments]
#        CAMPAIGN=1 pc_b_run.sh OUT_DIR [campaign arguments]     (no viewer needed)
set -u
D=${1:?output directory}; shift
ss -ltn | grep -qE ':(2000|8100) ' && { echo "port 2000 or 8100 is in use: someone else's CARLA?"; exit 9; }
[ -n "${CAMPAIGN:-}" ] || ss -ltn | grep -q ':5600 ' || { echo "no viewer on port 5600: start pc_a_view.sh on PC A first"; exit 9; }
pgrep -f CarlaUnreal >/dev/null && { echo "a CARLA is already running"; exit 9; }
mkdir -p "$(dirname "$D")" && mkdir "$D" || exit 9
cd ~/carla/Carla-1.0-Linux-Shipping || exit 9
setsid ./CarlaUnreal.sh -RenderOffScreen -nosound -carla-rpc-port=2000 >"$D/carla.log" 2>&1 & C=$!
trap 'kill -- -$C 2>/dev/null; sleep 5; kill -9 -- -$C 2>/dev/null' EXIT
for _ in $(seq 60); do ss -ltn | grep -q ':2000 ' && break; sleep 2; done
sleep 10
cd ~/fvpc_adas || exit 9
M=(run_carla --live 127.0.0.1); [ -n "${CAMPAIGN:-}" ] && M=(campaign)
~/fvpc_adas_venv/bin/python -m "adas.carla_bridge.${M[0]}" "${M[@]:1}" --out "$D/out" "$@" 2>&1 | tee "$D/run.log"
exit "${PIPESTATUS[0]}"
