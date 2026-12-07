# adas — FSD-style stack from math + pretrained AI

A full driving stack for CARLA 1.0: perception → prediction → planning → control → safety → HMI. It is built
from classical math (MPC, LQR, EKF/IMM, lattice and piecewise-jerk QPs, RANSAC, occupancy grids) plus pretrained
models used exactly as shipped (YOLO26n detector, a monocular depth model). Nothing is trained, fine-tuned or
learned end-to-end.

Every feature is **opt-in behind a flag**. With all flags off the stack reproduces the baseline bit-for-bit
(identity check: 51/51 runs, no differing columns).

Status tags used in the code: `[SIM-SURROGATE]` = runs against the surrogate plant only, `[SIM-CARLA, not validated]` =
runs in CARLA but has no real-vehicle validation. **None of this is road-ready.**

## Demo media

Screenshots (`docs/media/screens/`):

| | |
|---|---|
| ![P8 live, FSD layers](../docs/media/screens/p8_live_s25.png) | ![HUD v8 with YOLO26](../docs/media/screens/hud_v8_yolo26.png) |
| P8 live drive in RViz (ENGAGED, max \|e_y\| 0.034 m) | LiDAR HUD with YOLO26n detections |
| ![M7 live](../docs/media/screens/m7_live_s45.png) | ![RViz command center](../docs/media/screens/rviz_final_1203.png) |
| M7 live drive (n=800 ticks, max \|e_y\| 0.103 m) | RViz command center (first full live smoke) |

More screenshots: [p8_live_s45](../docs/media/screens/p8_live_s45.png),
[p8_offline_layers](../docs/media/screens/p8_offline_layers.png), [m7_live_s25](../docs/media/screens/m7_live_s25.png),
[hud_v6](../docs/media/screens/hud_v6.png), [hud_v7](../docs/media/screens/hud_v7.png),
[rviz_live](../docs/media/screens/rviz_live_1203.png), [rviz_v2_first_live](../docs/media/screens/rviz_v2_first_live_1203.png),
[rviz_pca (PC B → PC A view)](../docs/media/screens/rviz_pca_1203.png).

Video clips (`docs/media/clips/`, CARLA closed loop):

| Clip | Scenario |
|---|---|
| [Town04_Opt_s00_ey050_v139_ey0_0p5.mp4](../docs/media/clips/Town04_Opt_s00_ey050_v139_ey0_0p5.mp4) | Lane keeping from a 0.5 m initial offset at 13.9 m/s |
| [Town10HD_Opt_s02_ey000_v139_npc5.mp4](../docs/media/clips/Town10HD_Opt_s02_ey000_v139_npc5.mp4) | Town10 with 5 NPC vehicles |
| [Town10HD_Opt_s02_ey000_v139_lead_brake.mp4](../docs/media/clips/Town10HD_Opt_s02_ey000_v139_lead_brake.mp4) | Lead vehicle hard-brakes (ACC/AEB) |
| [vru_ped_40_time.mp4](../docs/media/clips/vru_ped_40_time.mp4) | Crossing pedestrian, 40 km/h |
| [vru_ped_vis_40_time.mp4](../docs/media/clips/vru_ped_vis_40_time.mp4) / [vru_ped_vis_60_time.mp4](../docs/media/clips/vru_ped_vis_60_time.mp4) | Pedestrian with late visibility, 40 / 60 km/h |
| [vru_cyc_20_time.mp4](../docs/media/clips/vru_cyc_20_time.mp4) | Crossing cyclist, 20 km/h |
| [vru_cyc_40_collision.mp4](../docs/media/clips/vru_cyc_40_collision.mp4) / [vru_cyc_60_collision.mp4](../docs/media/clips/vru_cyc_60_collision.mp4) | Crossing cyclist, 40 / 60 km/h — **collision cases** (kept as known failures) |

## Systems

| Package | What it does |
|---|---|
| `core/` | Immutable data contracts shared by all modules; small numeric helpers |
| `vehicle/` | Kinematic bicycle + exact-ZOH lateral error model (controller side); dynamic single-track surrogate plant with deliberate model mismatch |
| `road/` | Arc-length reference paths from curvature segments, track generators, curvature-map views for MPC preview and curve speed |
| `perception/` | YOLO26n 2D detection (ONNX/TensorRT/Ultralytics, lazy) lifted to 3D; monocular depth → ground RANSAC → log-odds occupancy grid (0.2 m); classical camera lane markings; traffic-light colour; CV tracker and IMM (CV + CTRV/EKF) with Mahalanobis gating + Hungarian association |
| `localization/` | Frenet-frame EKF, offline replay fixtures and acceptance scoring |
| `prediction/` | Multi-modal trajectories: lane-following with IDM speed + CTRV free motion; constant velocity for pedestrians |
| `planning/` | A* route over a lane graph; Werling Frenet lattice planner; Apollo-style piecewise-jerk QPs (OSQP) for path and speed; tactical behaviour (keep / lane change / abort / evade) with quintic lane-change references; stop at red/yellow lights; jurisdiction rules |
| `features/` | ACC (constant time gap, Stop&Go), AEB (required deceleration, staged), LDW/LKA (TLC), BSW/LCA, TSR, speed planner (curve cap + braking envelope + jerk limit), in-path target selection, VRU caution cap |
| `control/` | LTV lateral MPC (dense QP, DAQP), discrete LQR oracle, geometric fallbacks (pure pursuit / Stanley), longitudinal FF + PI with anti-windup |
| `arbitration/` | Single-writer control arbiter |
| `safety/` | Runtime monitors M1–M9 → health; safety envelope clamps; perception-health monitors; traffic-light plausibility; hybrid AI-control safety shield with shadow evaluator |
| `supervisor/` | Statechart (table is data) driven by health + driver + vehicle guards: ENGAGED / degraded / SAFE_STOP … |
| `hmi/` | Instrument-cluster view, DMS escalation, steering-torque override detection, rule-status view |
| `canbus/` | DBC-style CAN-FD frames with CRC-8, deterministic virtual bus with fault injection |
| `compliance/` | Regulatory-style post-run checks over a log |
| `sim/` | Shared per-tick pipeline (used by the surrogate and CARLA), closed-loop runner, scenario catalogue, fault-injection suite, comfort/tracking metrics, digital-twin hook |
| `carla_bridge/` | CARLA 1.0 world adapter, sensor rig, route adapter, lights, closed-loop runner `run_carla`, case × map campaign |
| `eval/` | Truth collection, perception accuracy (P1–P3), 30+ route suite (P4), Leaderboard-style A/B/C scoring (P7) |
| `viz/` | Camera overlay, Rerun export, FSD layer packing, live TCP link to ROS |
| `ros/` | ROS 2 live node + RViz command center: 3D scene markers, HUD gauges, panels, digital-twin panels, warning sounds |

Design documents: [`docs/project_design/`](../docs/project_design/) (requirements, algorithms, state/control, perception,
localization, model card). Roadmap and plans: [`docs/superpowers/plans/`](../docs/superpowers/plans/). Safety
traceability and HARA draft: [`safety/docs/`](safety/docs/).

## Results (CARLA 1.0, quality Low, measured 2026-12-04)

Acceptance numbers were never relaxed; a miss is reported as a miss.

| Area | Result | Verdict |
|---|---|---|
| Unit/integration tests | 1180 passed, 1 skipped, 1 xfailed | PASS |
| Baseline identity (flags off) | 51/51 runs, no differing columns | PASS |
| Jerk matrix (M7) | 90/90 runs, 180/180 gates | PASS |
| Live lane keeping | M7 max \|e_y\| 0.103 m (n=800); P8 max \|e_y\| 0.034 m | PASS |
| Latency (RTX 3080 Ti, CARLA running) | YOLO26n TRT p50/p99 2.77/3.77 ms; depth 5.17/5.79 ms | PASS |
| Detection recall | 0.667 | MISS |
| Depth AbsRel / BEV RMSE | 0.213; 3.51 m @20 m, 26.5 m @50 m (oracle-segmentation assisted) | MISS |
| Lane error | 0.84 m (ego lane 0.872 m); adjacent lanes / stop lines not implemented | MISS |
| Prediction ADE/FDE | 3.08 / 4.79 m | MISS |
| Tracking ID switches | 1.35 per 100 m | MISS |
| Occupancy false-free | 0 % (oracle-segmentation assisted) | PASS |
| Driving Score A / B / C | 0.366 / 0.351 / 0.394; red-light runs 0; B had 1 collision | P7 PASS, P4 completion MISS |

Known problems (next work):
1. **Standstill deadlock** on 13 routes: the VRU-caution feed-forward (`features/vru_caution.py`) is applied
   before the lattice speed cap (`sim/pipeline.py`), and `speed_planner` then clamps `v_ref` to 0.
2. **Weak classical lane perception** drives SAFE_STOP on 22–24 % of ticks and the low route completion.

## Running

```bash
# tests (CPU only)
python -m pytest adas/tests -p no:cacheprovider -q -o addopts=

# CARLA server (separate shell)
./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000 -quality-level=Low

# one closed-loop drive; all features are opt-in flags
python -m adas.carla_bridge.run_carla --map Town04_Opt --seconds 60 --lattice --perception-health \
    --object-source ai --ai-model models/yolo26n.engine --camera control --out runs/demo

# Leaderboard-style A/B/C suite
python -m adas.eval.leaderboard run --routes adas/eval/routes_v1.json --out runs/lb

# live RViz command center: PC B runs CARLA + live node, PC A views
bash adas/ros/pc_b_run.sh      # see also start_rviz.sh / pc_a_view.sh
```

`run_carla --help` lists all flags. Model weights and engines are not in git; put them in `models/`.
