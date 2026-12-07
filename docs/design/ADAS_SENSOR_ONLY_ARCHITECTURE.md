# ADAS Sensor-Only Architecture ("config R")

Status: design + audit, 2026-12-06. Branch `adas`. Code under `adas/` was read, not changed.

Requirement: the car perceives everything itself. In the driving loop the only simulator-derived
input is GNSS. Allowed: CARLA sensors (RGB cameras, LiDAR, radar, IMU, GNSS) and a wheel-speed /
odometry model, plus an offline HD map (OpenDRIVE). Forbidden: `world.get_actors()` truth objects,
truth ego pose / station / e_y, waypoint-derived lane state, traffic-light truth, oracle
(semantic) segmentation.

## 1. Truth-leak audit

Scope: `adas/carla_bridge/{world,bridge,run_carla,route_adapter,lights}.py`, `adas/sim/pipeline.py`.
Line numbers are from the working tree at audit time (another agent is editing; re-grep before fixing).
"Eval" = used only for metrics/logging, allowed. "Setup" = scenario construction, not a driving input.

| # | file:line | Truth read | Stack input fed | Class | Replacement |
|---|---|---|---|---|---|
| L1 | world.py:115-122 `read_ego` (get_transform, get_velocity, get_angular_velocity) | ego pose x,y,psi, v, yaw rate | `EgoTick.truth` -> `WorldObs.v, r`, `truth` (LateralInput) | LEAK | v: wheel-speed odometry; r, a: IMU; pose: GNSS+IMU+odom EKF (sec 3.4) |
| L2 | world.py:99-102 `longitudinal_accel` (get_acceleration) | ego accel | `EgoTick.a` -> longitudinal control / jerk | LEAK | IMU accel x (bias-compensated) |
| L3 | world.py:116-117 + `truth_from_carla` | ego station s, e_y, e_psi, kappa on the path (privileged projection) | `WorldObs.truth` = `LateralInput` -> pipeline.py:563 `_gt_tick`, :687 `measure_lane`, :705 `_estimated_input` | LEAK (largest) | s from EKF + HD-map projection; e_y/e_psi from lane_cam fused with map (sec 3.4, 3.6) |
| L4 | world.py:144-155 `actor_truth` (get_transform/get_velocity/get_acceleration/bounding_box of any actor) | every NPC/VRU: s_rear, lateral l, v, a, size, kind | `WorldObs.actors` -> pipeline (prediction, AEB, ACC, lattice) | LEAK | camera YOLO + depth/LiDAR/radar fusion -> IMM tracks (sec 3.5) |
| L5 | world.py:470-474 `_all_actors`, world.py:507 `obs()` building `actors` | NPC + VRU actor lists (`session.npcs`, `vru.actor`) | same as L4 | LEAK | same as L4 |
| L6 | world.py:188-190 `ego_lane_width` (map.get_waypoint at ego) | lane width at truth ego pose | VRU setback (run_carla.py:246) | Setup | OK (scenario spawn only); not a driving input |
| L7 | world.py:510-514 `_solid_lines` (map.get_waypoint(ego).lane_change) | allowed lane change left/right at truth pose | `WorldObs.solid_left/right` -> lane-change behaviour | LEAK | HD-map attribute at EKF pose + camera marking type (solid/dashed) from lane_cam |
| L8 | world.py:507-508 -> lights.py:67-78 `light_states` (get_actors().filter(traffic_light), get_state) | traffic light colour per signal | `WorldObs.signals` -> planning/signals.py (stop at red) | LEAK | light_cam HSV classifier on YOLO "traffic light" box, head position from HD-map signal landmarks (sec 3.7) |
| L9 | lights.py:137 (get_actors filter traffic_light, used for the light helper class) | light actor handle | scenario/light forcing | Setup/eval | OK if only forcing scenario state; verify it is not read by the loop |
| L10 | world.py:405-421 `route_signs` (waypoint.get_landmarks_of_type) | OpenDRIVE speed-limit landmarks ahead of route | `WorldObs.signs` -> TSR speed cap | HD-MAP | ALLOWED (offline map); gate by EKF pose, optionally confirm with camera sign detection |
| L11 | world.py:385-402 `spawn_npcs`, `_lane_at` (map.get_waypoint, get_left/right_lane) | spawn geometry | scenario setup | Setup | OK |
| L12 | world.py:333-357 VRU rig (map.get_waypoint at x,y; set_target_velocity) | scenario actuation | scenario only | Setup | OK |
| L13 | world.py:445-476 `brake_lead`, `_pick_lead` (actor_truth) | lead selection for the scripted lead-brake event | scenario trigger | Setup | OK (drives the NPC, not the ego) |
| L14 | world.py:172-183 `truth_gap`; run_carla.py:395 | true bumper gap | log column `gap`; run_carla.py:291 lead speed | Eval | OK, keep as ground-truth metric |
| L15 | world.py:484-491 `log_vru` | VRU truth trace | log | Eval | OK |
| L16 | bridge.py:408-420 collision sensor `_on_collision`; world.py:503 `collided=session.collided`; run_carla.py:416-419 ends run with "collision" | physics contact latch | `WorldObs.collided` -> pipeline.py:215/723 `collision=obs.collided` (LoopOut) | Eval, check | Eval/terminate OK; confirm `collided` is not read by supervisor/safety. A real car would use IMU crash detection |
| L17 | bridge.py:131 `route_start_waypoint` / run_carla.py:491-493 `path_along_lane` (map from spawn waypoint) | route geometry from map | `Path` (reference route, A* equivalent) | HD-MAP | ALLOWED (offline map + a planned route); the runtime must not re-project the truth pose |
| L18 | bridge.py:460 `teleport_lateral` (get_transform) | spawn offset | scenario setup | Setup | OK |
| L19 | pipeline.py:211 `poles` ("TRUE landmark positions") + :569 landmark sensor | synthetic poles at true positions, surrogate sensor | `LandmarkSensorConfig` localisation (loc_mode="est") | LEAK (synthetic) | real LiDAR/camera landmark detection (pole/sign/lane-marking) matched to HD map |
| L20 | pipeline.py:36-40, :687 surrogate camera: `measure_lane(obs.truth.rear, ...)` adds noise to truth | lane e_y/psi/kappa = truth + noise | `LaneEstimate` | LEAK (surrogate) | `perception/lane_cam.detect_lane` on real RGB (exists, not wired as the only source) |
| L21 | pipeline.py:160, :230 `signals_enabled` "simulator truth" | light state | planning | LEAK | same as L8 |
| L22 | perception (README results table) "oracle-segmentation assisted" depth BEV / occupancy | CARLA semantic camera labels | occupancy/ground, BEV metrics | LEAK | learned or geometric (RANSAC) ground + free space, no semantic camera |

Counts (22 rows): 11 driving-loop leaks (L1-L5, L7, L8, L19, L20, L21, L22; L21 duplicates L8, so 10 distinct),
2 allowed offline HD-map reads (L10, L17), 3 eval-only (L14, L15, L16 - check L16), 6 scenario-setup only
(L6, L9, L11, L12, L13, L18). By class: ego state 3, object truth 2, lane/lane-change 3, traffic light 2,
synthetic/oracle perception 3 (some rows count in two classes).

Not found in audited files: `get_actors()` for objects outside lights.py, semantic/instance segmentation
cameras in the bridge files (the oracle segmentation is in the perception bench / README results), no `get_traffic_light`
call other than lights.py.

Fix pattern: introduce a `SensorObs` dataclass (images, LiDAR, radar, IMU, GNSS, wheel speed) and have
`CarlaWorld.obs()` fill it from sensor callbacks only. Move L1-L5, L7, L8 into a separate `TruthOracle` used only
by the logger (`_log_tick`, `truth_gap`). Add a CI test that greps the loop path (`pipeline.py`, sensor
adapters) for forbidden CARLA calls and an import-boundary test that `adas/sim/pipeline.py` never receives
`LateralInput` truth fields when `cfg.sensor_only` is on.

## 2. Sensor suite

All sensors synchronous with the 20 Hz world tick (dt = 0.05 s). Ego frame: x forward, y right (matches the stack), z up.

| Sensor | Pose (m, from rear axle) | Rate | Spec / noise model |
|---|---|---|---|
| Front camera (main) | (1.6, 0.0, 1.5), pitch -2 deg | 20 Hz | 1280x720, FOV 90, ISP exposure noise; used by YOLO, lane, depth, lights. Latency 1 frame (t_meas = t - t_lat) |
| Front narrow camera (tele) | (1.6, 0.0, 1.5) | 20 Hz | FOV 30, for traffic lights and far objects (>60 m) |
| Surround cams (L/R/rear) | (0.8, +-0.9, 1.3), (-1.0, 0, 1.3) | 20 Hz | FOV 120; adjacent-lane and blind-spot objects, lane change |
| LiDAR | roof (0.9, 0, 1.9) | 20 Hz | 64 ch, 100 m, 0.05 m range sigma, 1-2 % dropout, 5 Hz-free (sync at 20 Hz); ground RANSAC + clustering |
| Front radar | bumper (3.6, 0, 0.5) | 20 Hz | 150 m, FOV 30 x 10, range sigma 0.2 m, range-rate sigma 0.1 m/s, azimuth sigma 1.0 deg; ACC/AEB primary range-rate |
| IMU | CoG | 100 Hz (subsampled to 20 Hz in the loop, 100 Hz in the EKF predict) | gyro noise 0.01 rad/s + bias random walk 1e-4 rad/s; accel noise 0.05 m/s2 + bias 0.02 m/s2 |
| GNSS | roof | 10 Hz (hold last between fixes) | sigma 1.5 m horizontal, 3 m vertical, slowly varying bias (Gauss-Markov, tau 120 s, sigma 1.0 m), 0.05 m/s velocity sigma, outage windows for tests |
| Wheel speed / odometry | rear axle | 100 Hz -> 20 Hz | speed from wheel ticks: scale error 0.5 % (tyre radius), quantisation 0.02 m/s, steering angle from column sensor with 0.2 deg noise |

CARLA mapping: `sensor.camera.rgb`, `sensor.lidar.ray_cast`, `sensor.other.radar`, `sensor.other.imu`,
`sensor.other.gnss`; wheel speed is modelled in the bridge from the vehicle plant's own state with the noise above (never raw `get_velocity` passed through unmodified). CARLA's own GNSS noise parameters are set; the bias process is added in the adapter.

## 3. Target architecture

### 3.1 Existing modules to reuse

| Stage | Module | Status |
|---|---|---|
| Lane camera | `perception/lane_cam.py` (`detect_lane`, marking_points, polynomial fit) | exists, error 0.84 m |
| Object detection | `perception/ai_detector.py` (YOLO26n TensorRT, 2.77/3.77 ms p50/p99) | exists, recall 0.667 |
| Depth | depth model (5.17/5.79 ms), `perception/lift.py` (`box_to_3d`, `depth_to_cloud`, `unproject`) | AbsRel 0.213 |
| Ground / free space | `perception/ground.py` (RANSAC), `perception/occupancy.py` | exists, validated with oracle seg |
| Tracking | `perception/imm.py`, `perception/tracker.py` | 1.35 ID switches/100 m |
| Traffic light | `perception/light_cam.py` (`classify_light`, `head_box`, `pick_head`) | exists, needs detector-driven box |
| Localisation | `localization/frenet_ekf.py`, `acceptance.py`, `replay.py`; `safety/loc_monitor.py` | EKF in Frenet; needs GNSS/IMU/odom + map matching |
| Prediction | `prediction/predict.py` | ADE/FDE 3.08/4.79 m |
| Planning | `planning/lattice.py`, `pjso.py`, `behavior.py`, `lane_change.py`, `route.py` (A*), `rules.py`, `signals.py` | exist |
| Control | `control/lateral_mpc.py`, `longitudinal.py` (ACC), `lqr.py`, `geometric.py` | exist |
| Safety | `safety/perception_health.py`, `loc_monitor.py`, `light_plausibility.py`, `monitors.py`, `envelope.py`, `shield.py` (AEB) | exist |
| Supervision | `supervisor/statechart.py`, `supervisor.py`; `arbitration/` | exist |

### 3.2 Data flow

```mermaid
flowchart LR
  subgraph S[Sensors only]
    CAM[Cameras 20Hz] --- LID[LiDAR 20Hz] --- RAD[Radar 20Hz]
    IMU[IMU 100Hz] --- GNSS[GNSS 10Hz] --- WHL[Wheel speed/steer]
  end
  HD[(HD map OpenDRIVE offline)]
  CAM --> YOLO[YOLO26n det] --> FUS[Fusion: box+depth+LiDAR+radar]
  CAM --> DEP[Depth] --> FUS
  LID --> GND[Ground RANSAC] --> OCC[Occupancy / free space]
  LID --> FUS
  RAD --> FUS
  FUS --> TRK[IMM tracker]
  TRK --> PRED[Prediction]
  CAM --> LANE[lane_cam]
  CAM --> TL[light_cam on YOLO TL box]
  HD --> TL
  IMU --> EKF[Localization EKF]
  GNSS --> EKF
  WHL --> EKF
  LANE --> MM[Map matching to HD map]
  LID --> MM
  HD --> MM --> EKF
  EKF --> ROUTE[Route A* + HD-map lane graph]
  HD --> ROUTE
  LANE --> LS[Lane state e_y, e_psi, kappa]
  EKF --> LS
  TRK --> BEH[Behaviour / lane change]
  OCC --> LAT[Lattice + PJSO]
  PRED --> LAT
  TL --> BEH
  ROUTE --> BEH --> LAT --> MPC[Lateral MPC + ACC]
  TRK --> AEB[AEB shield]
  AEB --> ACT[Actuation]
  MPC --> ACT
  H[Health monitors] --> SUP[Supervisor / MRM]
  SUP --> ACT
  YOLO --> H
  LANE --> H
  EKF --> H
  TL --> H
```

### 3.3 Timing budget (20 Hz = 50 ms, RTX 3080 Ti)

Pipelined: sensor capture at t, camera stages run on the GPU of frame t while planning uses output of t-1 only when stated.

| Stage | Budget (p99) | Notes |
|---|---|---|
| Sensor decode + sync | 3 ms | CARLA callback queue, message copy |
| YOLO26n TRT | 4 ms (measured 3.77) | GPU stream A |
| Depth | 6 ms (measured 5.79) | GPU stream B, concurrent with YOLO |
| LiDAR ground + cluster | 4 ms | CPU/GPU, concurrent |
| Lane (lane_cam) | 3 ms | CPU, concurrent |
| Traffic light | 1 ms | crop only |
| Fusion + IMM tracker | 3 ms | CPU |
| Localization EKF + map matching | 2 ms | CPU, runs before planners |
| Prediction | 2 ms | CPU |
| Behaviour + lattice + PJSO | 8 ms | CPU |
| MPC + ACC | 6 ms | CPU (measured solver time to be logged) |
| Safety monitors + supervisor + AEB | 2 ms | CPU, AEB also direct from radar |
| Actuation write | 1 ms | |
| Critical path total | ~32 ms | headroom 18 ms; end-to-end latency < 80 ms incl. 1-frame sensor lag |

Gate: p99 loop time < 45 ms with CARLA running (the README latency numbers were measured with CARLA running).

### 3.4 Localization

Filter: error-state EKF, state [x, y, psi, v, b_gyro, b_acc, b_gnss_x, b_gnss_y] in a local ENU frame.
- Predict: IMU gyro/accel at 100 Hz, wheel speed as velocity pseudo-measurement (scale-error state optional).
- GNSS update 10 Hz: position innovation with sigma 1.5 m and bias states (random walk), chi-square gate (reject > 9.2 for 2 DOF); no heading from GNSS below 2 m/s.
- Map matching (the accuracy source): the HD map gives lane centrelines and marking geometry. lane_cam yields lateral offset e_y and e_psi to the ego lane markings; each frame constrain the EKF position perpendicular to the lane centreline (sigma 0.15 m) and heading (sigma 1 deg) when lane confidence is high. Longitudinal constraint: HD-map landmarks (poles, signs, stop lines, intersection entries) detected by LiDAR/camera and associated by nearest neighbour within a gate; sigma 0.5 m. Between landmarks longitudinal error grows with odometry only (about 0.5 %).
- Output: pose + covariance + `(s, e_y)` via projection of the EKF pose on the HD route. The existing `frenet_ekf.py` is retained as the downstream Frenet smoother; `loc_monitor.py` consumes the covariance and innovation statistics.
- Acceptance: lateral error p95 < 0.30 m, heading p95 < 1.5 deg, longitudinal p95 < 1.5 m over the leaderboard routes; GNSS outage 10 s degrades lateral error < 0.5 m (lane map matching holds).

### 3.5 Object pipeline

1. Camera YOLO -> 2D boxes + class (car, truck, bus, bike, pedestrian), score thresholds per class.
2. Range per box, in order of preference: radar (azimuth gate, gives range and range-rate, no class); LiDAR cluster inside the frustum of the box (median of the in-box points); depth model + `lift.box_to_3d` (ground-contact fallback for far objects).
3. Fusion: association of camera box with radar target and LiDAR cluster by gated Mahalanobis distance in (range, azimuth); unmatched LiDAR clusters in the corridor form class-unknown "static obstacle" candidates (safety-relevant even if YOLO misses); unmatched radar-only moving targets are kept as low-confidence tracks.
4. IMM tracker (CV / CA / CT): measurement noise by source (radar range 0.2 m, LiDAR 0.15 m, depth 5-10 percent range); track confirmation 3 of 5; ID association uses appearance (box IoU on prediction) + position.
5. Output `ActorTruth`-compatible `Track` list in the Frenet path frame via the EKF pose, so prediction/lattice/AEB code keeps its interface.

### 3.6 Lane pipeline

- lane_cam on the main camera, ground-plane (IPM) lifted marking points, polynomial/clothoid fit, ego-lane left+right with confidence.
- Add adjacent-lane detection and marking type (solid/dashed) from the surround cameras and the narrow camera; replaces `_solid_lines` (L7).
- Fuse with the HD map: lane centreline curvature kappa and lane width come from the map at the EKF pose, camera supplies e_y and e_psi; disagreement between map-predicted and camera lateral offset > 0.5 m for 1 s raises `lane_confidence` low.
- Dead-reckon on odometry/IMU for up to 2 s when lane_cam drops out (existing `LaneEstimate` dead-reckon path).

### 3.7 Traffic-light pipeline

YOLO "traffic light" class on the narrow camera, restricted to a window predicted from the HD-map signal landmarks of the next signal on the route (the map provides the expected head position and the stop line station). `light_cam.classify_light` (HSV blobs, lamp position) gives red/yellow/green/unknown. Temporal filter: 3-frame hysteresis, `safety/light_plausibility.py` cross-checks the sequence (green->yellow->red). Unknown within 60 m of a mapped signal -> treated as red (conservative) with a comfortable stop; stop-line position from the map plus camera stop-line refinement.

### 3.8 Health monitors, degradation and MRM

| Failure | Detector | Degradation | MRM |
|---|---|---|---|
| Lane lost (confidence low) | `perception_health` | lane from map + odometry dead-reckon for 2 s, speed cap 60 percent | after 2 s: driver takeover request + controlled stop in lane |
| Camera blind / low contrast | brightness + sharpness + detection rate | radar+LiDAR only for objects, no lane change, speed cap | stop in lane |
| Detector miss rate (LiDAR cluster without any camera box repeatedly) | cross-sensor consistency | trust LiDAR/radar tracks, widen safety margins | AEB stays on radar |
| Localization covariance grows / GNSS outage | `loc_monitor` | lateral from lane map matching only, no route lane change, speed cap | stop if lateral sigma > 0.5 m |
| Traffic light unknown | `light_plausibility` | treat as red | stop at the line |
| Radar failure | heartbeat + range sanity | LiDAR+camera ACC, lower speed cap | handover |
| Perception latency over budget | loop timer | drop optional stages (depth BEV), keep radar/lane | MRM after 3 overruns |

The supervisor statechart (`supervisor/statechart.py`) already provides ACTIVE / DEGRADED / SAFE_STOP; add the health inputs above. The README reports SAFE_STOP on 22-24 percent of ticks from weak classical lane perception; the target is under 1 percent on config R.

## 4. Gaps against acceptance

Measured numbers from `adas/README.md` (2026-12-04).

| Module | Current | Acceptance (config R) | Gap |
|---|---|---|---|
| Detection | recall 0.667 | recall >= 0.90 (cars within 60 m, IoU 0.5), precision >= 0.9 | fine-tune YOLO on CARLA data (night, rain, occlusion), tele camera, radar/LiDAR backup |
| Depth | AbsRel 0.213; BEV RMSE 3.51 m @20 m, 26.5 m @50 m (oracle-seg assisted) | AbsRel <= 0.10; BEV RMSE <= 1 m @20 m, <= 3 m @50 m; no oracle | depth metric scale from LiDAR, remove semantic dependency, LiDAR range as primary |
| Lane | error 0.84 m (ego lane 0.872 m); no adjacent lanes / stop lines | e_y p95 <= 0.15 m; adjacent lanes + marking type; stop lines | learned lane detector or better IPM; HD-map fusion; surround cameras |
| Prediction | ADE/FDE 3.08/4.79 m | ADE <= 1.0 m, FDE <= 2.0 m (3 s horizon, HD-map lane-aware) | lane-graph conditioned CV/CT mixture, tune on tracked (not truth) inputs |
| Tracking | 1.35 ID switches/100 m | <= 0.3 per 100 m | radar-assisted association, appearance cue, occlusion handling |
| Occupancy | false-free 0 percent, oracle-assisted | 0 percent without oracle | LiDAR ground RANSAC + free space; evaluate with config R |
| Localization | synthetic landmark and surrogate sensors (L19) | lateral p95 <= 0.30 m with real sensors | GNSS+IMU+odom EKF, map matching |
| Traffic light | simulator truth | detection + colour accuracy >= 99 percent within 50 m | wire YOLO + light_cam + HD-map windows |
| Supervisor/health | SAFE_STOP 22-24 percent of ticks | < 1 percent, MRM latency tested | new health inputs, degraded modes |
| Driving score | A/B/C 0.366/0.351/0.394, B 1 collision, completion MISS | config R within 10 percent of truth-assisted baseline, zero collisions | all of the above; standstill deadlock fixes already in progress (opt-in flags) |

Top 5 gaps (priority): (1) ego state / lane / station truth (L1-L3, L20) replaced by EKF + lane map-matching; (2) object truth (L4, L5) replaced by sensor fusion + IMM; (3) lane perception 0.84 m error and adjacent lanes; (4) detection recall 0.667 and tracking ID switches 1.35; (5) traffic-light truth (L8) and oracle segmentation (L22).

## 5. Implementation plan

Each step ends with unit tests plus a CARLA run; flags default OFF so the baseline-identity gate (51/51) stays valid.

| Step | Work | Acceptance criteria |
|---|---|---|
| R0 | Leak guard: `SensorObs` boundary, `TruthOracle` for logging only, CI grep/import test, `--sensor-only` flag | test fails if loop code touches forbidden CARLA calls; baseline identity unchanged with flag off |
| R1 | Sensor suite + noise models in the bridge (cameras, LiDAR, radar, IMU, GNSS with bias, wheel speed) | per-sensor noise statistics match section 2 (unit test), 20 Hz sync, no dropped frames over 10 min |
| R2 | Localization: GNSS+IMU+odom EKF, lane map matching, landmark association from LiDAR/camera | lateral p95 <= 0.30 m, heading p95 <= 1.5 deg, GNSS outage 10 s < 0.5 m; replay test in `localization/replay.py` |
| R3 | Lane: wire `lane_cam` as the only lane source, HD-map fusion, marking type, adjacent lanes | e_y p95 <= 0.15 m (vs map-projected truth, eval only), no SAFE_STOP from lane loss on > 1 percent of ticks |
| R4 | Objects: LiDAR/radar/camera fusion -> IMM, replace `actors` | recall >= 0.90 cars <= 60 m, ID switches <= 0.3/100 m, range error p95 <= 1 m @40 m, AEB triggers on the lead-brake scenario with zero collisions |
| R5 | Traffic lights: detector-driven box + HD-map windows + hysteresis | red-light runs 0, colour accuracy >= 99 percent within 50 m |
| R6 | Free space/occupancy without semantic camera | false-free 0 percent on config R, BEV RMSE targets of section 4 |
| R7 | Prediction retune on tracked inputs | ADE <= 1.0 m, FDE <= 2.0 m (eval vs truth) |
| R8 | Health monitors and MRM wiring, fault-injection tests (camera blind, GNSS outage, radar dead) | each failure in section 3.8 ends in the specified state, no collision, SAFE_STOP < 1 percent of nominal ticks |
| R9 | Leaderboard run of config R | see below |

## 6. Evaluation config "R" (sensors only)

`--config R` = `--sensor-only` plus:
- inputs: cameras, LiDAR, radar, IMU, GNSS (1.5 m + bias), wheel speed; HD map OpenDRIVE (offline); route as a goal list.
- forbidden (enforced by the R0 guard): `get_actors`, truth ego transform/velocity/acceleration in the loop, `map.get_waypoint` at the ego pose, traffic light `get_state`, semantic/instance camera, collision truth in control.
- truth allowed only in `TruthOracle` for metrics (e_y error, localization error, detection recall, gap, collision).
- leaderboard rows: A (truth-assisted baseline), B (existing surrogate sensors), C (existing), R (sensors only). Report Driving Score, completion, collisions, red-light runs, SAFE_STOP fraction, localization p95, detection recall, ID switches, loop p99 time. Same routes, seeds, weather and NPC counts as A/B/C.
- Pass criteria for R: zero collisions on the standard routes, completion >= 90 percent of baseline A, Driving Score >= 0.9 x A, red-light 0, p99 loop < 45 ms.
- Reported honestly: misses stay misses (as in the README policy); do not relax thresholds.
