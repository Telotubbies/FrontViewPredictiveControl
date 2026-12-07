# Project Understanding: FrontViewPredictiveControl

Phase 0 · Baseline `project-ADAS@bdf90c2` · 2026-11-25 · Status: **understanding of the existing project, not a validated description**

## 1. What the project is

FrontViewPredictiveControl is a CARLA-simulator research project with three parts:

1. Lane keeping from a single forward-facing RGB camera. The pipeline is lane segmentation, then ground-plane projection, then a polynomial lane model and a lateral reference.
2. A model predictive controller (MPC) for combined lateral and longitudinal control, using a kinematic bicycle model solved with CasADi/IPOPT. Pure Pursuit is the fallback.
3. A layer of advanced driver-assistance (ADAS) functions on top: AEB, ACC, LDW, LKA, BSW/LCA, TSR, TJA/Stop&Go, a safety override and stuck recovery. A dashboard and telemetry run alongside.

## 2. Stated objectives (inferred from README, config and code)

| # | Objective | Source |
|---|---|---|
| O1 | Keep the ego vehicle centred in its lane using the front camera | README, `pipeline.py` |
| O2 | Track a target speed (default 25 km/h) and slow down in curves | `config/default.yaml`, `pipeline.py:194-201` |
| O3 | Use MPC for smooth, constraint-respecting control, with a fallback | `lane_mpc.py`, `pure_pursuit.py` |
| O4 | Provide ADAS functions with clear priority (AEB highest) | `arbitrator.py:5-10` |
| O5 | Observability: live dashboard, InfluxDB/Grafana, run logs and metrics | `telemetry/`, `metrics/`, `gui/` |
| O6 | A lightweight segmentation network (DSUNet) for real-time lane detection | `dsunet_training/`, README |

## 3. Operating context

- **Simulator.** The target is CARLA 1.0 (UE 5.8, Chaos physics), installed locally at `B:\04_Simulation\CARLA\CARLA_1.0`. The AdditionalMaps pack is installed: Town04_Opt (highway) and Town01–07_Opt are available, and Town10HD_Opt is in the base package.
- **Python client.** The CARLA 1.0 wheel (cp310–cp315). The existing venv `venv_carla1` lacks torch, casadi and opencv.
- **Sensors in code.** One RGB camera, 640×480, FOV 90°, mounted at x = 1.5 m, z = 2.0 m, pitch −8°. There are no radar, LiDAR, IMU, GNSS, collision or lane-invasion sensors.
- **Privileged inputs in code.** Map waypoints for the lane state and lane mask, and `world.get_actors()` for obstacles, traffic lights and signs.
- **Operational design domain, implied.** Daytime, good weather, marked urban and highway roads in CARLA towns, speeds of 25 km/h and above (the MPC speed limit is 20 m/s). No ODD is formally defined anywhere in the repo.

## 4. Current maturity, honestly stated

| Aspect | Maturity |
|---|---|
| Lane keeping on map ground truth | Implemented. Closed-loop performance is not measured in this review. |
| Lane keeping from camera only | **Not achieved by the default configuration**: perception contributes ≤ 20 % (EXISTING_SYSTEM_AUDIT C-P2). It also carries a geometry bug (C-P1). |
| MPC | Implemented as a baseline. Solver status is unchecked, and the cost is inconsistent on curves. |
| ADAS | Implemented as modules that use ground-truth actors. Arbitration and failure handling are unsafe (C-R1, C-R2). |
| Determinism and reproducibility | Absent (async mode, wall clock) |
| Safety engineering | No HARA, FMEA or safety case. The existing docs/design claims ISO 26262 / ASIL without evidence. |
| Testing | About 624 unit test functions, mostly open-loop or mocked. CI runs 5 files, and there is no closed-loop test. |

## 5. Main conclusion for the design review

Most of the needed pieces exist. What is missing is a trustworthy integration:
- deterministic simulation time;
- one authority for each command;
- an explicit system state machine with degraded and minimal-risk modes;
- a clear separation between privileged ground truth (allowed for evaluation and as an oracle) and the perception path (what is being evaluated);
- closed-loop verification.

The design work in Phase 3 should therefore restructure and harden the system, not add new features. The large "Tesla-like" scope in `docs/design/` (8 cameras, V2X, ASIL D) is out of scope and not feasible for this project. See FINAL_PROJECT_DESIGN_REVIEW.md.
