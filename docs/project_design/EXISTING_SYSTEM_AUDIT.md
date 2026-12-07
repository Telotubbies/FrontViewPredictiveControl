# Existing System Audit: FrontViewPredictiveControl

| Item | Value |
|---|---|
| Phase | 0 (Discovery). Read-only audit; no code was changed. |
| Baseline | Branch `project-ADAS` @ `bdf90c2` (2026-11-25) |
| Target simulator | CARLA 1.0 (UE 5.8, Chaos physics) |
| Method | Static reading by four audit teams (runtime, control, perception, CARLA), plus lead spot-checks. |

**Evidence labels:**
- **[V]** The lead engineer verified this personally: reran the code path, re-ran the maths, or grepped.
- **[R]** Reported by an audit team with a file:line reference but not independently re-checked.
- **[I]** Inferred.

No finding below comes from running the system closed-loop in CARLA. **None of these behaviours has been measured.**

---

## 1. What actually runs (live path)

```
main.py (root) ──> src/main.py: ADASApp.run()   (monolithic loop, ~260 lines)
   camera.listen ──> queue(maxsize=2, drop-oldest)        [async CARLA, wall clock]
   get_waypoints(vehicle, world.get_map())  ──> wp_state  (MAP GROUND TRUTH)
   LKAPipeline.step()  (src/pipeline.py)
       LaneTrajectoryPipeline.process(rgb, world, vehicle)
           P1 mask  = LaneDetector.detect_lanes_carla  -> map waypoints drawn as lines (GROUND TRUTH)
           P2 ray-ground back-projection               -> pitch-sign bug (C-P1)
           P3 left/right split, y = c2 x^2 + c1 x + c0
           KalmanPoly + CubicSpline trajectory
       fusion.apply_fusion   (map >= 80 %, perception <= 20 %)
       LaneMPC.solve  (CasADi/IPOPT, kinematic bicycle, N=10, dt=0.1)
       steer_to_carla -> EMA(0.8) -> SafetyOverride clamps
   ADASManager.update(world)  (obstacles/TSR from world.get_actors = GROUND TRUTH)
   ControlArbitrator.arbitrate (MPC < ADAS < Safety < Stuck < AEB)
   vehicle.apply_control(...)            <- call #1
   stuck_recovery.update(...) again      <- duplicate
   vehicle.apply_control(...)            <- call #2 (overrides #1, incl. AEB)
   telemetry / metrics / dashboard
```

Dead or parallel implementations, not wired into the live path:
- `PipelineOrchestrator` and nodes (imported, never instantiated, `src/main.py:51-62`).
- `core/mpc_runner.py` and `managers/control_manager.py`. They call `mpc.solve(...)` with keyword arguments that `LaneMPC.solve` does not accept, so they would crash at runtime. [R]
- `algorithms/lane_keep_assist_step.py`, which holds the adaptive horizon and the per-frame rate limits.
- `control/pure_pursuit.HybridController`, which mixes radian and normalised units.
- `gui/worker.py`, which has its own loop and `load_world("Town04")`.
- `scripts/run_*.py`.
- The LSTM smoother (no weights or training script are in the repo).
- The real classical CV detector `perception/classical/detector.py`.
- Two hand-tuned BEV homographies.

## 2. Findings by severity

Severity follows `~/.claude/rules/ecc/common/code-review.md`.

### CRITICAL (the system's safety or the validity of any result is compromised)

| ID | Finding | Evidence |
|---|---|---|
| C-R1 | **Stuck recovery runs twice per tick and `apply_control` is called twice.** The second call can override the AEB full-brake command. Stuck counters run at about 2× speed, and the arbitrator discards stuck's steer/throttle/brake (it returns only `reverse`, which is never applied). | `src/main.py:417,426,434`; `src/control/arbitrator.py:182-211` [R, consistent with lead reading before compaction] |
| C-R2 | **Safety-relevant failures fail silently and the system stays active.** ADAS/AEB exceptions are logged at DEBUG level and the command falls back to plain MPC. There is no degraded mode and no driver alert. | `src/main.py:328-329`; `src/control/arbitrator.py:157-193` [R] |
| C-R3 | **No data-freshness watchdog.** `STALE_PERCEPTION_S` is used only in dead code, and a stale frame can be reused forever. There is no loop-overrun, connection-loss or frame-age check. | `src/main.py:239-240`; `src/core/mpc_runner.py:216` [R] |
| C-P1 | **Camera back-projection pitch sign error.** The rotation built for pitch = −8° puts the optical axis at (0.990, 0, **+0.139**) in the vehicle frame, i.e. 8° *up*, while CARLA mounts the camera 8° *down*. The effective error is about 16°. Range is overestimated by up to about 2× (row 400: about 2.9 m true vs about 5.9 m modelled). This biases lane width, heading and curvature, and the 2.0–5.5 m width gate. | `src/perception/lane_trajectory.py:1570-1581` **[V: numeric check]** |
| C-P2 | **The default "perception" is ground truth.** `USE_CLASSICAL_DETECTOR: true` draws CARLA map waypoints (±1.8 m) into a mask. Fusion then gives ≥ 80 % weight to the map state, and the perception weight is `UNET_CENTER_WEIGHT` = 0.20. `WP_CTE_WEIGHT` is not referenced anywhere in `src/`. **No perception-quality or closed-loop-from-camera claim can be supported by default runs.** | `config/default.yaml:23`; `lane_detector.py:316-414`; `fusion.py:44-63` [V: grep] |
| C-P3 | **The ground-truth lane mask uses a broken transform composition.** `vehicle_transform * camera_transform` raises TypeError on CARLA 1.0 because `carla.Transform` has no `__mul__`. The fallback adds the camera offset in the *world* frame without rotating it by yaw, and sums Euler angles. Whenever yaw ≠ 0 the camera is mislocated by up to about 1.5 m and the mask is mis-projected. `ego_lane_mask.py:56-59` also defaults to a different mount (x 2.0, z 1.4, pitch 0). | `lane_detector.py:296-310` **[V: ran it on the carla 1.0 wheel: `TypeError: unsupported operand type(s) for *`]** |
| C-C1 | **An MPC solver failure is reported as success.** There is no check of `solver.stats()['success']` or `return_status`. Fallback triggers only on a Python exception, and there is no `max_cpu_time`. | `src/control/lane_mpc.py:277-283,362` **[V: grep]** |
| C-C2 | **Actuator model not taken from the vehicle.** Wheelbase L = 2.875 and max steer 0.7 rad are hard-coded, and `get_physics_control` is never called. On Chaos vehicles the normalised-to-radian steering gain is therefore unknown. | `lane_mpc.py:101-102,376-378` [V: grep] |

### HIGH

| ID | Finding | Evidence |
|---|---|---|
| H-R1 | **Asynchronous CARLA with wall-clock timing.** There is no `apply_settings`, `synchronous_mode` or `world.tick()`. TTC, dt and log timestamps all use `time.time()`, and the loop is paced by `sleep`. Runs are **not reproducible**. | `src/core/carla_interface.py:57-68`; `main.py:227,282,399,468-474` [R] |
| H-R2 | **The camera image and the vehicle state are not time-aligned.** Frame id and timestamp are discarded, and the pose is read at the moment the frame is consumed. | `main.py:200-220,245-246` [R] |
| H-R3 | **An exception in `pipeline.step()` ends the run without commanding a brake.** | `main.py:261,497-501` [R] |
| H-R4 | **AEB uses TTC only.** Thresholds are 2.5 s / 1.0 s, the proportional brake is capped at 0.8, and there is no latch or hysteresis (it releases once stopped). It also uses ground-truth actors. | `safety/emergency_braking_adaptive_cruise_control.py:21-22,97-105,160-162` [R] |
| H-R5 | **No system-level state machine.** `running` is a bool, and per-feature enums can be active at the same time. Conflicts are resolved by overwrite order. | `main.py:105`; `lane_departure_warning.py:55`; `traffic_jam_assist_stop_go.py:38` [R] |
| H-C1 | **The MPC cost is inconsistent on curves.** Lateral error is penalised against the straight line y = 0 while the heading target follows the curve. The cte and heading parameters P[5] and P[6] are unused. | `lane_mpc.py:215-225` [R] |
| H-C2 | **The safety steer clamp uses the wrong unit.** The 0.40 *rad* limit is applied to a *normalised* steer, so it caps steering at 40 % of lock (about 0.28 rad MPC-equivalent). | `safety/override.py:115-123` **[V]** |
| H-C3 | **Clipping hides large errors.** Fusion clips CTE to ±0.55 m, heading to ±0.25 rad and κ to 0.035 m⁻¹. The 2.0 m CTE safety intervention therefore **can never fire**. | `fusion.py:65-67`; `override.py:245` [R] |
| H-C4 | **Unmodelled lag.** An EMA with α = 0.8 at 20 Hz has τ = 0.05/ln(1.25) ≈ **0.22 s** (95 % settling ≈ 0.67 s). It is not in the MPC model, and the MPC's `_prev_u` is not the command actually applied. | `pipeline.py:211` [V: arithmetic] |
| H-C5 | **Tuning comes from code, not config.** The live MPC weights are hard-coded in `pipeline.py:102-111`, and the `mpc:` block in YAML is unused. | [R] |
| H-P1 | **Confidence measures mask coverage, not fit quality.** It is about 1.0 in ground-truth mode, and the `waypoint_only` flag gates nothing. | `lane_trajectory.py:1679-1680,1994` [R] |
| H-P2 | **No model checkpoint or dataset in the repo.** The DSUNet split is a random 70/15/15 split of sequential frames, so near-duplicate frames leak between train and test. The output head also mismatches: the model emits 1-channel sigmoid but the runtime applies softmax and takes `[0,1]`. | `dsunet.py:68`; `lane_detector.py:463`; `carla_lane_dataset.py:64-86` [R] |
| H-P3 | **Whole-map `generate_waypoints(1.5)` every frame** (CPU hotspot). | `lane_detector.py:318` [R] |
| H-P4 | **Ego-lane selection is only y ≷ ±0.3 m.** Opposing and junction lanes are present in the mask. | `lane_trajectory.py:1716+` [R] |

### MEDIUM

- **`max_steer_rate` declared but never constrained.** The MPC speed bound of 20 m/s makes the problem infeasible above 72 km/h. (`lane_mpc.py:103,258-261`) [V]
- **Open-loop longitudinal mapping.** Throttle = a/3 and brake = −a/5, with no PID or drag/grade compensation. A kick-start forces throttle ≥ 0.55 when v < 0.6 m/s, and this interacts with ADAS stops. (`lane_mpc.py:380-388`; `pipeline.py:214-216`) [R]
- **Pure Pursuit fallback is not bumpless.** Its EMA is reset on every MPC success, and the fallback triggers only on an exception. [R]
- **Stacked filtering.** The filters are: sticky mask OR, KalmanLaneTracker, KalmanPoly (Q/R = 16, so it barely filters), CurvatureSmoother, then state EMA, then steer EMA. Cumulative lag is estimated at ≥ 0.3–0.5 s. [R/I]
- **Inconsistent metric scales.** XM_PER_PIX = 3.5/520, YM = 32/640, BEV_PX_PER_M = 35, CTE_TO_METERS = 3.5. [R]
- **Camera extrinsics duplicated as magic numbers** in three places and never read from the sensor. [R]
- **CI problems.** It imports `alg.reference`, a package that does not exist. Only 5 unit files run; integration is `if: false`; ADAS and arbitrator tests are not in CI. (`.github/workflows/ci.yml:58,89`) [R]
- **CLI arguments not wired.** `--town`, `--duration` and `--record-dir` are dead, and `--classical` only changes a log string. `map_name` is always "unknown", `sim_time` is garbage, and `mpc_accel` is logged as a constant 0. [R]
- **Pipeline orchestrator swallows errors.** It uses a "continue with previous state" pattern. (`orchestrator.py:54-56`) [R]
- **Spawn code assumes blueprints exist.** It calls `blueprint_library.filter('vehicle.lincoln.mkz')[0]` and swallows spawn failures. The default `Town04` is not present in a base CARLA 1.0 install. [R; CARLA availability: see the CARLA design doc]

- **CARLA 1.0 API drift** (source: CARLA 1.0 CHANGELOG lines 24-26 and 87-90 and `python_api.md`, read locally):
  - `Waypoint.get_left_lane/get_right_lane` were renamed to `get_left_waypoint/get_right_waypoint` (`carla_input_output.py:84,93`).
  - The default camera `post_process_profile` is now AutomotiveHDR. Images look different from the frames the DSUNet was trained on.
  - The install docs point at the 0.10.0 wheel.
  - `vehicle.tesla.model3` is not in the UE5 vehicle list (`managers/carla_manager.py:90`, `gui/worker.py:96`, scripts).
  - `steering_curve` (default [[0,1],[10,0.5]]) makes the normalised steer → wheel-angle gain depend on speed. A single fixed rad/0.7 scaling cannot be correct.
  - [R, from the CARLA team report; the Tesla blueprint has not been checked against a live server]

### LOW

- **CARLA version is inconsistent across files.** README and CI say 0.9.16; `pyproject`, `requirements`, `carla_interface` and `docs/carla_ue5_integration.md` say 0.10.0.
- **`visualize_pipeline` crashes.** It reads `bev_window_vis = None` and calls the removed matplotlib `tostring_rgb`.
- **Comments disagree with code.** The UNet threshold comment says 0.2 but the code uses 0.02. A docstring says FOV 110° but the config says 90°.
- **No-op conditional.** `fusion.py:40` has a conditional whose branches are identical.
- **Very large file.** `lane_trajectory.py` is 2105 lines, above the 800-line soft ceiling.
- **Frame-count timers assume 60 fps.** `stuck_recovery.py:89` uses them, but the loop runs at 20 Hz.

## 3. What is sound (keep)

- **Sign conventions are consistent end to end.** CTE > 0 means right of path, heading > 0 means clockwise, κ > 0 means a right turn, δ > 0 means steer right. This matches CARLA's left-handed frame. (`carla_input_output.py:112-172`) [R]
- **The forward camera projection is correct.** `lane_detector.py:334-342` uses CARLA `get_inverse_matrix` and the correct UE-to-OpenCV axis map. [R]
- **Lane-model parameterisation is the right choice.** The active path fits y = f(x) in metres in the vehicle frame, and curvature is computed exactly: κ = y''/(1+y'²)^{3/2}. [R]
- **The kinematic bicycle MPC structure is a reasonable baseline.** It uses multiple shooting, a CasADi/IPOPT warm start, and cost terms for rate and jerk. Its validity limits are discussed in ALGORITHM_AND_MATHEMATICAL_FOUNDATIONS.md.
- **InfluxDB telemetry degrades safely** when the server is absent. [R]
- **The ADAS features exist as separable modules** with their own enums and unit tests: AEB/ACC, LDW, BSW/LCA, TJA, TSR.

## 4. Documentation vs reality

| Claim (where) | Reality |
|---|---|
| CARLA 0.9.16 (README, CI) | Code expects the 0.10.0 wheel. The target is 1.0. |
| 100 Hz control, 10 ms budget (docs/design/01) | 20 Hz wall-clock loop, MPC dt 0.1 s |
| 8-camera rig, LiDAR, radar, ESKF, HD map (docs/design/01-02) | One front RGB camera. Obstacles come from simulator ground truth. |
| "ISO 26262-compatible decomposition", ASIL (docs/design/01,07) | No redundancy, watchdog, MRM, hazard analysis or safety case evidence |
| DSUNet IoU 0.861 / Dice 0.916 (memory and summary; `eval_results/latest/test_results.json` shows 0.8607 / 0.9157) | Numbers exist in JSON, but they cannot be reproduced: there is no checkpoint, no dataset, and the test split leaks frames. The README states only target ranges. |
| "5.16× lighter / 1.61× faster" (README) | These come from the external DSUNet paper (see RESEARCH_BIBLIOGRAPHY.md) and were not measured on this model. |
| "Full ADAS suite active" (log, `main.py:180`) | ADAS failures are silently dropped (C-R2). |
| Test count (about 624 `def test_` across 31 files) | CI runs 5 files. There are no closed-loop or sign-convention tests. |

## 5. Dependency map (live path)

```
config/default.yaml ─┬─> src/pipeline.py ─┬─> perception/lane_trajectory.py ─> perception/lane_detector.py ─> carla.Map (GT)
                     │                    ├─> algorithms/fusion.py <── carla_input_output.get_waypoints (GT)
                     │                    ├─> control/lane_mpc.py ─> casadi (IPOPT)
                     │                    │      └─> control/pure_pursuit.py
                     │                    └─> safety/override.py
                     ├─> adas/adas_manager.py ─> safety/{aeb_acc, ldw, bsw_lca, tja}, perception/traffic_sign_recognition
                     │                              └─> bridge/obstacles.py ─> world.get_actors (GT)
                     ├─> control/arbitrator.py ─> safety/stuck_recovery.py
                     └─> telemetry/*, metrics/*, gui/*
External: carla (wheel), numpy, scipy, opencv, torch (optional at runtime), casadi, PyQt/pygame, influxdb_client (optional)
```
