#!/usr/bin/env bash
# RTX 3080 Ti power/performance profile manager for FrontViewPredictiveControl
# Usage:
#   sudo bash scripts/gpu_profile.sh 180w    # Sweet Spot (180W, +165 MHz, max 1575 MHz)
#   sudo bash scripts/gpu_profile.sh 150w    # Ultra Eco  (150W, +150 MHz, max 1410 MHz)
#   sudo bash scripts/gpu_profile.sh 200w    # Max <200W  (200W, +180 MHz, max 1680 MHz)
#   sudo bash scripts/gpu_profile.sh reset   # Restore stock (350W, 0 MHz, unlocked clocks)
#   bash scripts/gpu_profile.sh status       # Show current GPU state

set -euo pipefail

GPU_ID="${GPU_ID:-0}"
PROFILE="${1:-status}"

set_vf_offset() {
    local offset_mhz="$1"
    python3 - "$GPU_ID" "$offset_mhz" <<'PY'
import ctypes, sys
idx = int(sys.argv[1])
offset = int(sys.argv[2])
nvml = ctypes.CDLL("libnvidia-ml.so.1")
rc = nvml.nvmlInit_v2()
if rc != 0:
    print(f"nvmlInit_v2 failed: {rc}", file=sys.stderr)
    sys.exit(rc)
try:
    h = ctypes.c_void_p()
    rc = nvml.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(h))
    if rc != 0:
        print(f"nvmlDeviceGetHandleByIndex_v2 failed: {rc}", file=sys.stderr)
        sys.exit(rc)
    rc = nvml.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(offset))
    if rc != 0:
        print(f"nvmlDeviceSetGpcClkVfOffset({offset}) failed: {rc}", file=sys.stderr)
        sys.exit(rc)
    print(f"Core VF offset set to {offset:+d} MHz")
finally:
    nvml.nvmlShutdown()
PY
}

show_status() {
    nvidia-smi -i "$GPU_ID" --query-gpu=name,persistence_mode,pstate,temperature.gpu,fan.speed,power.draw,power.limit,clocks.gr,clocks.sm,clocks.mem,memory.used,memory.total --format=csv
}

apply_profile() {
    local pl="$1"
    local offset="$2"
    local max_clk="$3"

    nvidia-smi -i "$GPU_ID" -pm 1
    nvidia-smi -i "$GPU_ID" -pl "$pl"
    nvidia-smi -i "$GPU_ID" -lgc "210,${max_clk}"
    set_vf_offset "$offset"
    echo "Applied profile '${PROFILE}': PL=${pl}W, Offset=+${offset} MHz, Clock=210..${max_clk} MHz"
    show_status
}

case "$PROFILE" in
    150w|eco)
        apply_profile 150 150 1410
        ;;
    180w|sweet|sweetspot)
        apply_profile 180 165 1575
        ;;
    200w|best|max)
        # Winner from 8-pattern sweep (P7): best Perf/W (0.962) & lowest p99 (6.71 ms)
        apply_profile 200 165 1740
        ;;
    reset|stock)
        set_vf_offset 0
        nvidia-smi -i "$GPU_ID" -rgc
        nvidia-smi -i "$GPU_ID" -pl 350
        echo "Restored stock GPU settings (350W, unlocked clocks, 0 MHz offset)"
        show_status
        ;;
    status)
        show_status
        ;;
    *)
        echo "Usage: $0 {150w|180w|200w|reset|status}" >&2
        exit 1
        ;;
esac
