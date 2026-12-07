# ADAS Full Digital Twin — SDLC Plan (2026-12-03)

**Scope:** `adas/` only. Never modify `src/`. No git write commands (`adas/` is untracked).
**Constraints:** Opt-in flags, bit-identical baseline when flags off, frozen slotted dataclasses, pure functions, type hints, functions <= 50 lines, files <= 800 lines, LF endings, no new mandatory dependencies (must pass in `fvpc_adas` venv on PC A and PC B).
**Hardware Verified (2026-12-03):**
- PC A: Windows, `C:\Users\Gigabyte\.venvs\fvpc_adas` (Py 3.12.10, numpy, scipy, osqp, PIL, carla, pytest).
- PC B: `tg@192.168.110.104` (`supawich-B760M-Pro-RS-D4`), RTX 3080 Ti (12 GB, 11.5 GB free), ROS 2 Jazzy, `~/fvpc_adas_venv` (Py 3.12.3, same packages).

## SDLC Phases & Swarm Ownership

### Stage 1 — Parallel Core Modules (Disjoint Files, TDD, Ponytail Full)
1. **P1 Virtual ECU & CAN-FD Twin** (`canbus-ecu`, Hydrogen)
   - Files: `adas/canbus/__init__.py`, `adas/canbus/dbc.py`, `adas/canbus/bus.py`, `adas/tests/test_canbus.py`
   - Delivers: DBC frame encode/decode (`ADAS_CMD`, `VEH_STATE`, `ECU_DIAG`) with alive counter (0..15), CRC-8, timestamp, latency/jitter, fault injection (drop/stale/corrupt/freeze), and DTC reporting.
2. **P2 AI Perception & Multi-Object Tracker** (`ai-perception`, Hydrogen)
   - Files: `adas/perception/ai_detector.py`, `adas/perception/tracker.py`, `adas/tests/test_ai_perception.py`
   - Delivers: Pluggable AI detector (`car`, `truck`, `cyclist`, `pedestrian`, `traffic_light`, `lane`) supporting ONNX/Ultralytics when installed + deterministic lightweight fallback; 2D->3D projection (`adas/viz/camera_math.py`) + ground-plane/LiDAR fusion; Kalman/IoU tracker strictly separated from simulator truth.
3. **P3 Hybrid Control Safety Shield & Shadow Eval** (`safety-shield`, Hydrogen)
   - Files: `adas/safety/shield.py`, `adas/tests/test_safety_shield.py`
   - Delivers: Deterministic RSS-style Safety Shield (stopping-distance margin, VRU/lead intrusion override, lateral-jerk/solid-line barrier, CAN bus fault -> `DEGRADED`/`MRM`) + `shadow_compare(truth, ai)` metrics (precision, recall, RMSE).
4. **P4 RViz2 Digital Twin Panels** (`rviz-twin`, Hydrogen)
   - Files: `adas/ros/twin_panels.py`, `adas/tests/test_twin_panels.py`
   - Delivers: Standalone Pillow panels (no `adas` import, WSL Python compatible): `draw_can_ecu(header)` (bus health, alive counter, drops, latency, DTC, shield status) and `draw_perception_cmp(header)` (AI vs Truth counts, recall, latency), gracefully showing `"no data"` on old recordings.

### Stage 2 — Opt-in Wiring, Verification & PC B Deployment (Coordinator + Targeted Workers)
- Wire opt-in flags into `adas/sim/pipeline.py`, `adas/viz/live_link.py`, `adas/ros/live_node.py`, `adas/ros/adas.rviz`.
- Run focused tests, full pytest suite, line-ending check, and bit-identity check.
- Sync `adas/` to PC B (`~/fvpc_adas/adas`) and verify ROS 2 Jazzy node + RViz2 panels.
