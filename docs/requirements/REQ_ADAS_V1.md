# ADAS V1 Requirements Specification (`REQ_ADAS_V1`)

> **Status:** ADOPTED (2026-12-07) — Governed by [`docs/process/SDLC.md`](../process/SDLC.md) §3 and [`docs/design/ROADMAP.md`](../design/ROADMAP.md)  
> **Maturity Tag:** `[SIM-CARLA, not validated]` — Simulation acceptance baseline only. **Nothing in this specification constitutes road-worthiness or regulatory certification.**

This document specifies the top-level product requirements and subsystem requirements for the `adas` V1 stack across **SIM** (simulator baseline) and **REAL** (`--sensor-only`) configurations on CARLA 1.0.

---

## Summary Matrix

| REQ ID | Title | Key Metric / Invariant | Verification | Safety Tag | Current Status |
|---|---|---|---|---|---|
| `REQ-SYS-001` | REAL Closed-Loop Driving Acceptance | DS `>= 0.9 × SIM`, completion `>= 90%` of SIM (36 routes) | `CARLA` | ASIL-B (guidance) | `[SIM-CARLA, not validated]` — suite running |
| `REQ-SYS-002` | Sensor-Only Truth Boundary | Zero simulator-truth calls in REAL online loop | `unit`, `analysis` | ASIL-D (guidance) | `[SIM-CARLA, not validated]` — guard landed |
| `REQ-SYS-003` | Opt-In Flags & Baseline Identity | Flags-off bit-identical; default flip only after G5 full suite | `parity`, `CARLA` | ASIL-B (guidance) | `[SIM-CARLA, not validated]` — policy adopted |
| `REQ-SAF-001` | Collision Avoidance & Fail-Safe Supervision | `0` collisions; AEB/RSS non-overridable; M1–M9 -> MRM/SAFE_STOP `<= 0.2 s` fault detect | `unit`, `integration`, `CARLA` | ASIL-D (guidance) | `[SIM-CARLA, not validated]` — RSS landed, re-eval pending |
| `REQ-SAF-002` | Red-Light Compliance & Signal Plausibility | `0` red-light runs; unknown signal `< 60 m` treated as RED | `unit`, `integration`, `CARLA` | ASIL-C (guidance) | `[SIM-CARLA, not validated]` — strip reader + filter active |
| `REQ-LOC-001` | Sensor-Only Localization Accuracy & Integrity | Median `max|e_y| <= 0.30 m`, no route `> 1.0 m`, M9 gate active | `unit`, `integration`, `CARLA` | ASIL-C (guidance) | `[SIM-CARLA, not validated]` — smoke `0.02–0.20 m` |
| `REQ-PER-001` | Sensor-Only Perception & Health Monitoring | Learned lane/LiDAR/radar/light without truth leaks; `perception_health` active | `unit`, `CARLA`, `analysis` | ASIL-C (guidance) | `[SIM-CARLA, not validated]` — partial (recall/TL gaps) |
| `REQ-CTL-001` | Bounded Lateral & Longitudinal Control | MPC/LQR/PP within steering/rate/jerk envelopes; smooth arbitration | `unit`, `parity`, `CARLA` | ASIL-D (guidance) | `[SIM-CARLA, not validated]` — verified in surrogate/SIM |
| `REQ-PERF-001` | Real-Time 20 Hz Loop Latency Budget | Loop `p99 < 45 ms` (stretch `< 25 ms`) on RTX 3080 Ti with CARLA | `analysis`, `CARLA` | ASIL-B (guidance) | `[SIM-CARLA, not validated]` — **MISS** (`~75–85 ms` Python REAL) |

---

## 1. System Requirements (`SYS`)

### `REQ-SYS-001` — REAL Closed-Loop Driving Acceptance (Done-Definition)
- **Statement:** When operating in the **REAL** (`--sensor-only`) configuration on CARLA 1.0, the `adas` stack **SHALL** achieve a Driving Score (DS) of at least `0.9 × SIM baseline` and a route completion rate of at least `90%` of the SIM baseline across the 36 non-holdout development routes (`adas/eval/routes_v1.json`), with zero collisions and zero red-light runs.
- **Rationale:** Without a quantitative parity target against the SIM baseline, sensor-only development can either over-tune on a single route or silently degrade driving competence while avoiding crashes by staying stopped. Measuring DS and completion across 36 diverse routes and locking 4 holdout routes for release-only evaluation prevents overfitting (SDLC §3, §8; `docs/design/ROADMAP.md`).
- **Acceptance Criteria:**
  1. `Driving Score (REAL) >= 0.90 * Driving Score (SIM baseline)` over all 36 non-holdout routes (`>= 2` seeds for statistical validity; SDLC §8).
  2. `Route Completion (REAL) >= 0.90 * Route Completion (SIM baseline)` over the 36 non-holdout routes.
  3. `Collisions == 0` and `Red-light runs == 0` (cross-referenced with `REQ-SAF-001` and `REQ-SAF-002`).
  4. The 4 holdout routes (`holdout: true` in `adas/eval/routes_v1.json`) are executed once at release (Gate **G6**), labelled explicitly in the report, and never tuned on afterwards.
  5. Thresholds are **never lowered** to make a release pass.
- **Verification Method:** `CARLA` (full SIM + REAL suite via `adas/eval/leaderboard.py`, documented in `docs/reports/YYYY-MM-DD-<topic>.md`).
- **ODD Scope:** CARLA 1.0 (`-RenderOffScreen -nosound -quality-level=Low`), 36 non-holdout + 4 holdout routes, `SIM` and `REAL` configs only.
- **Safety Relevance:** `ASIL-B` (guidance — system-level competence & non-degradation).
- **Status Tag:** `[SIM-CARLA, not validated]` (Stream 1 Step 5 evaluation running).
- **Traceability:**
  - Design: `docs/design/ROADMAP.md`, `docs/process/SDLC.md` §3, §8
  - Code: `adas/eval/leaderboard.py`, `adas/eval/routes_v1.json`
  - Tests / Reports: `adas/tests/test_eval_leaderboard.py`, `docs/reports/`

---

### `REQ-SYS-002` — Sensor-Only Truth Boundary Enforcement
- **Statement:** In the **REAL** (`--sensor-only`) online driving loop, the `adas` stack **SHALL** consume only simulated onboard sensor outputs (RGB cameras, LiDAR, radar, IMU, GNSS, noisy wheel-speed/steering odometry) and the offline OpenDRIVE HD map; it **SHALL NOT** access simulator ground truth (`world.get_actors()`, truth ego pose/velocity/acceleration, privileged waypoint projection, traffic-light truth, or semantic segmentation oracles).
- **Rationale:** Any single ground-truth leak invalidates every REAL perception, localization, and safety claim. As shown in the 22-item audit in `docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md` (10 distinct driving-loop leaks L1–L5, L7, L8, L19–L22), accidental truth access masks real perception defects. Enforcing a hexagonal port/adapter boundary with runtime fail-fast guards guarantees architectural integrity (see `docs/adr/0002-sensor-only-truth-boundary.md`).
- **Acceptance Criteria:**
  1. Runtime guards (`LoopSession`, `GuardedWorld`, `ForbiddenTruth`) raise `TruthLeakError` on any forbidden attribute or method access inside the driving loop.
  2. Static source inspection (`test_drive_source_has_no_truth_calls`, `test_sensor_rig_take_does_not_read_vehicle_pose`) confirms zero forbidden CARLA truth API calls before the metrics-only `TruthOracle` block.
  3. Simulator truth is strictly confined to `TruthOracle` (evaluation logging), scenario setup (spawning/scripted triggers), and offline training label collection (`data/recipes/`).
- **Verification Method:** `unit`, `analysis` (architectural fitness tests in CI).
- **ODD Scope:** REAL (`--sensor-only`) online driving loop on CARLA 1.0.
- **Safety Relevance:** `ASIL-D` (guidance — integrity of all REAL safety verification evidence).
- **Status Tag:** `[SIM-CARLA, not validated]`.
- **Traceability:**
  - Design / ADR: `docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md`, `docs/adr/0002-sensor-only-truth-boundary.md`
  - Code: `adas/carla_bridge/sensor_only.py` (`LoopSession`, `GuardedWorld`, `ForbiddenTruth`, `TruthOracle`, `SensorOnlyRig`)
  - Tests: `adas/tests/test_sensor_only.py` (`test_loop_session_blocks_truth_but_allows_actuation`, `test_guarded_world_blocks_obs_and_actor_lists`, `test_forbidden_truth_placeholder_raises_on_any_use`, `test_drive_source_has_no_truth_calls`, `test_sensor_rig_take_does_not_read_vehicle_pose`)

---

### `REQ-SYS-003` — Opt-In Feature Flags & Baseline Identity Gate
- **Statement:** Every new driving behaviour, perception model, planner feature, or native C++/Rust module **SHALL** be introduced behind an opt-in flag or configuration key (defaulting to OFF / Python reference); with all new flags off, the Python surrogate baseline output **SHALL** remain bit-identical to the prior trunk commit, and a default **SHALL** only be flipped after passing Gate **G5** (full SIM + REAL suite without regression).
- **Rationale:** Iterative 1-week development on a shared `adas` trunk risks silent regressions in unrelated safety modules. Enforcing opt-in toggles plus a bit-identical baseline identity gate decouples *deployment of code* from *activation of behavior*, and provides a clean Strangler-Fig seam for the C++/Rust migration (SDLC §4, §7, §12; `docs/adr/0003-opt-in-flags-and-parity-gate.md`).
- **Acceptance Criteria:**
  1. `tools/parity/ident.py` + `tools/parity/cmp_ident.py` exit `0` (exact bit-identical match) for every PR touching `adas/` with flags at default.
  2. Native C++/Rust modules (`impl: python | native`) pass documented tolerance parity (`atol 1e-9`, `rtol 1e-7` for deterministic double-precision CPU modules; explicitly documented float32/GPU bounds for TensorRT) before default flip.
  3. Default flips and model promotions are classified as `Default change` (SDLC §12) and require a full SIM + REAL CARLA report (`docs/reports/`) showing no regression.
- **Verification Method:** `parity`, `unit`, `CARLA` (for default flips).
- **ODD Scope:** All modules under `adas/`, `cpp/`, `rust/`, and `configs/`.
- **Safety Relevance:** `ASIL-B` (guidance — regression prevention and safe rollout).
- **Status Tag:** `[SIM-CARLA, not validated]`.
- **Traceability:**
  - Design / ADR: `docs/process/SDLC.md` §4, §7, §12; `docs/design/CPP_RUST_MIGRATION.md`; `docs/adr/0003-opt-in-flags-and-parity-gate.md`
  - Code / Tools: `tools/parity/ident.py`, `tools/parity/cmp_ident.py`, `adas/sim/pipeline.py` (`StackConfig`)
  - Tests: `adas/tests/test_sdlc_gates.py`, `adas/tests/test_m6_flags.py`, `adas/tests/test_planning_integration.py` (`test_default_config_keeps_the_stack_behaviour_free`), `adas/tests/test_p6_faults.py` (`test_shield_off_is_the_default_and_logs_no_shield_columns`)

---

## 2. Safety & Supervision Requirements (`SAF` / `SUP`)

### `REQ-SAF-001` — Zero Collisions, Non-Overridable AEB/RSS Shield, and Fail-Safe Supervision
- **Statement:** The `adas` stack **SHALL** achieve `0` collisions across the 36 non-holdout evaluation routes by combining: (a) an AEB braking authority that no other function can override, (b) a Responsibility-Sensitive Safety (RSS) longitudinal/lateral proper-response envelope applied before actuation, and (c) runtime monitors **M1–M9** feeding a deterministic single-transition-per-tick Supervisor statechart (`ENGAGED -> DEGRADED -> MRM -> SAFE_STOP`) that reaches a safe transition within `0.2 s` of a detected monitor fault and stops the vehicle (`v <= 0.1 m/s`) under injected faults.
- **Rationale:** Single-layer ML perception and trajectory planning cannot guarantee collision freedom on their own (e.g., 5 REAL collisions observed prior to RSS landing; H-01, H-02, H-05, H-09 in `docs/safety/HARA.md`). Defense-in-depth separates nominal optimization from deterministic, mathematically bounded safety envelopes and an auditable statechart.
- **Acceptance Criteria:**
  1. `Collisions == 0` across all 36 non-holdout CARLA routes (`SIM` and `REAL`, `>= 2` seeds).
  2. Arbiter invariant: AEB braking demand (`PARTIAL`, `FULL`, `HOLD`) is never reduced by ACC, lattice, or planner commands (`test_aeb_never_overridden_random`).
  3. RSS invariant: `proper_response` commands `accel <= -b_min_lon` (`-4.0 m/s²` default) when longitudinal gap `< d_lon_min`, and blocks steering toward an adjacent object when lateral gap `< d_lat_min`.
  4. Supervisor statechart table (`adas/supervisor/statechart.py`) passes `validate_table()` (unique priorities, all guards used, no self-loops, `SHUTDOWN` terminal) and exhaustive oracle verification (`100%` transition coverage).
  5. Fault-injection suite (`adas/sim/fault_suite.py`) passes all 8 fault types across 3 geometries (`test_p6_faults.py`): `0` collisions, `v_end <= 0.1 m/s` on stop faults, `MRM`/`SAFE_STOP` entered within `T_REACT = 6.0 s` (`0.2 s` for direct M1–M8 monitor faults per `STM-02`), `shield_bypass == 0`, and non-vacuous shield intervention on `FS-braking-lead-50`.
- **Verification Method:** `unit`, `integration` (fault injection), `CARLA`.
- **ODD Scope:** Surrogate fault catalogue + CARLA 1.0 36 non-holdout routes (up to 90 km/h, stationary/braking leads, crossing VRUs, sensor/compute faults).
- **Safety Relevance:** `ASIL-D` (guidance — maps to SG-01, SG-02, SG-04). Requires Safety Owner G2 & G5 sign-off.
- **Status Tag:** `[SIM-CARLA, not validated]` (RSS landed in `1f55616` / `9599a6c`; full 36-route REAL collision re-verification in progress; crossing-VRU braking authority gap documented in `docs/safety/SAFETY_CASE.md`).
- **Traceability:**
  - Design / Safety: `docs/safety/HARA.md`, `docs/safety/SAFETY_CASE.md`, `adas/safety/docs/REQUIREMENTS_TRACE.md` (`AEB-01..05`, `STM-01..03`, `MON-01`, `LOC-01`)
  - Code: `adas/features/aeb.py`, `adas/safety/rss.py`, `adas/safety/shield.py`, `adas/safety/monitors.py`, `adas/safety/loc_monitor.py`, `adas/safety/envelope.py`, `adas/supervisor/statechart.py`, `adas/supervisor/supervisor.py`, `adas/arbitration/arbiter.py`
  - Tests: `adas/tests/test_aeb.py`, `adas/tests/test_rss.py`, `adas/tests/test_m7_safety.py`, `adas/tests/test_statechart.py`, `adas/tests/test_safety_shield.py`, `adas/tests/test_p6_faults.py`, `adas/tests/test_crossing_aeb.py`

---

### `REQ-SAF-002` — Zero Red-Light Violations & Signal Plausibility Filtering
- **Statement:** The `adas` stack **SHALL** achieve `0` red-light violations across all signalized intersections on the evaluation routes; in **REAL** mode, traffic-light classification **SHALL** operate strictly on camera observations localized via offline HD-map signal landmarks, apply temporal plausibility filtering (`adas/safety/light_plausibility.py`), and conservatively treat an `UNKNOWN` signal state within `60 m` of a mapped stop line as `RED`.
- **Rationale:** Running a red light at an urban intersection is an `S3` severe-injury hazard (H-14). Single-frame HSV or CNN classifiers exhibit transient false-green glitches; temporal hysteresis (`n_green = 60` frames / `3.0 s`) and fail-safe `UNKNOWN -> RED` handling reject transient misclassification without relying on simulator traffic-light truth (L8/L21).
- **Acceptance Criteria:**
  1. `Red-light runs == 0` on all 36 non-holdout CARLA routes (`SIM` and `REAL`).
  2. Injected `2.5 s` false-green glitch (`light_red_as_green` in `adas/sim/fault_suite.py`) stops cleanly before the stop line (`sig_ran_red == False`, 3/3 geometries).
  3. `UNKNOWN` state within `60 m` of a mapped stop line triggers a comfortable stop before the line.
  4. Known limitation explicitly documented (H-14/H-15): a persistent false-green longer than `3.0 s` is undetectable by a single camera and remains an open SOTIF residual risk.
- **Verification Method:** `unit`, `integration`, `CARLA`.
- **ODD Scope:** Signalized urban intersections in CARLA 1.0 (`SIM` and `REAL`), speeds up to 60 km/h.
- **Safety Relevance:** `ASIL-C` (guidance — maps to H-14, H-15).
- **Status Tag:** `[SIM-CARLA, not validated]` (classical strip reader + plausibility filter active; ResNet-18 TL model pending improved crop data).
- **Traceability:**
  - Design / Safety: `docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md` §3.7, `docs/safety/HARA.md` (H-14, H-15)
  - Code: `adas/perception/light_cam.py`, `adas/safety/light_plausibility.py`, `adas/planning/signals.py`
  - Tests: `adas/tests/test_light_cam.py`, `adas/tests/test_light_plausibility.py`, `adas/tests/test_signals.py`, `adas/tests/test_p6_faults.py` (`test_light_glitch_runs_the_red_without_plausibility`)

---

## 3. Localization Requirement (`LOC`)

### `REQ-LOC-001` — Sensor-Only Localization Accuracy & Integrity Gate (M9)
- **Statement:** In **REAL** mode, the localization subsystem **SHALL** estimate ego pose `(x, y, psi)` and path-frame coordinates `(s, e_y)` using only IMU, GNSS, wheel-speed odometry, LiDAR scan-to-map registration, and camera lane-to-HD-map matching, achieving a median route `max|e_y| <= 0.30 m` and worst-route `max|e_y| <= 1.0 m`, while Monitor **M9** (`adas/safety/loc_monitor.py`) continuously checks NIS, covariance, update age, curvature mismatch, and signed bias to gate map consumers and trigger `loc_lost -> MRM` upon integrity loss.
- **Rationale:** Prior to EKF settle/innovation gating and LiDAR scan-to-map alignment (`1f55616`), REAL localization error reached `0.6–1.9 m`, causing lane departures and map-projection errors. Bounding lateral error within `0.30 m` median (`<= 1.0 m` worst case) and gating map consumers via M9 ensures lateral control and route planning never act on silently diverged poses (TC-08).
- **Acceptance Criteria:**
  1. Across the 36 non-holdout CARLA routes in `REAL`: median `max|e_y| <= 0.30 m` and no single route exceeds `max|e_y| > 1.0 m`.
  2. Lateral pose error `p95 < 0.30 m`, heading error `p95 < 1.5 deg`, longitudinal error `p95 < 1.5 m`; during a `10 s` GNSS outage, lane/LiDAR map matching holds lateral error `< 0.50 m`.
  3. M9 (`LocMonitorConfig`: `sigma_ey_max = 0.10 m`, `sigma_s_max = 1.0 m`, `t_update_max = 0.3 s`, windowed k-of-n NIS, CUSUM/short-window signed bias) raises zero false alarms across nominal surrogate seeds while latching `loc_lost` within `1.0 s` (`0.3 s` detect + `0.7 s` degraded hold) of a sustained fault.
- **Verification Method:** `unit`, `integration`, `CARLA`.
- **ODD Scope:** CARLA 1.0 `REAL` routes with offline OpenDRIVE HD map, 10 Hz GNSS (with Gauss-Markov bias), 100 Hz IMU, 20 Hz LiDAR/camera.
- **Safety Relevance:** `ASIL-C` (guidance — maps to H-01, H-02, TC-08).
- **Status Tag:** `[SIM-CARLA, not validated]` (smoke routes improved from `0.6–1.9 m` to `0.02–0.20 m` in `1f55616`; 36-route full suite measurement running).
- **Traceability:**
  - Design: `docs/design/ROADMAP.md` (Stream 1 Step 2), `docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md` §3.4, `adas/safety/docs/REQUIREMENTS_TRACE.md` (`LOC-01`)
  - Code: `adas/localization/frenet_ekf.py`, `adas/localization/lidar_loc.py`, `adas/safety/loc_monitor.py`
  - Tests: `adas/tests/test_frenet_ekf.py`, `adas/tests/test_lidar_loc.py`, `adas/tests/test_loc_monitor.py`, `adas/tests/test_loc_consistency.py`, `adas/tests/test_loc_integration.py`, `adas/tests/test_loc_replay.py`

---

## 4. Perception Requirement (`PER`)

### `REQ-PER-001` — Sensor-Only Multi-Modal Perception & Health Monitoring
- **Statement:** In **REAL** mode, the perception subsystem **SHALL** estimate ego lane geometry (`e_y`, `e_psi`, `kappa`, confidence), 3D dynamic/static object tracks (vehicles, pedestrians, cyclists, unmatched LiDAR static obstacles), and traffic-light states exclusively from onboard sensors + offline HD map, and **SHALL** monitor sensor and model health (`adas/safety/perception_health.py`) to trigger deterministic degradation/MRM when camera, lane, depth, or latency checks fail.
- **Rationale:** Single-modality camera perception suffers from recall drops, depth mis-scale (`AbsRel 0.213`), and occlusions (H-09, H-10). Fusing learned lane U-Net (`val IoU 0.813`) with HD map/curb cues, fusing camera detections with LiDAR PointPillars (`car recall 0.66`, `ped recall 0.91`, `~0.2 m` centre error) + front radar range-rate + unmatched LiDAR static-obstacle fallback, and wrapping outputs in `perception_health` ensures that undetected classes or blocked cameras still result in safe braking or MRM.
- **Acceptance Criteria:**
  1. All perception models promoted to `REAL` are registered in `models/manifest.yaml` with `sha256`, permissive license (no GPL / non-commercial in online path; SDLC §10), dataset version (no holdout leakage), and verified offline val metrics + non-regressing CARLA smoke.
  2. Unmatched LiDAR clusters in the driving corridor are surfaced as class-unknown static obstacles and radar-only moving targets remain available to AEB/RSS even if camera detectors miss them (H-09 mitigation).
  3. `perception_health.py` stays `OK` for `1000` nominal ticks (`test_nominal_stays_ok_1000_ticks`) and drives safe stop (3/3) under injected `camera_drop`, `camera_dark`, `lane_conf`, `depth`, and `latency_2x_budget` faults (`test_p6_faults.py`).
  4. Learned lane U-Net val `IoU >= 0.80` (currently `0.813`) and offline object/prediction metrics are tracked without silent regression on fixed val splits (SDLC §9).
- **Verification Method:** `unit`, `integration`, `CARLA`, `analysis` (offline val benchmark + manifest audit).
- **ODD Scope:** CARLA 1.0 `REAL` multi-sensor suite (main/tele/surround RGB, 64-ch LiDAR, front radar), clear/standard CARLA lighting (adverse weather out of V1 ODD).
- **Safety Relevance:** `ASIL-C` (guidance — maps to H-04, H-05, H-09, H-10, H-12, H-13, TC-01, TC-02).
- **Status Tag:** `[SIM-CARLA, not validated]` (U-Net, PointPillars, BEV late fusion, MTR-lite landed; YOLO/PointPillars car recall and TL model remain active improvement items).
- **Traceability:**
  - Design: `docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md` §3.5–§3.8, `docs/design/ROADMAP.md` (Stream 1 Steps 3–4, Stream 2), `docs/design/TRAINING.md`, `adas/safety/docs/REQUIREMENTS_TRACE.md` (`LK-06`, `AEB-04`, `EX-P1..P8`)
  - Code: `adas/perception/lane_cam.py`, `adas/perception/lane_learned.py`, `adas/perception/ai_detector.py`, `adas/perception/pointpillars.py`, `adas/perception/imm.py`, `adas/perception/occupancy.py`, `adas/perception/ground.py`, `adas/safety/perception_health.py`
  - Tests: `adas/tests/test_ai_perception.py`, `adas/tests/test_lane_cam.py`, `adas/tests/test_learned_models.py`, `adas/tests/test_bev_fusion.py`, `adas/tests/test_perception_health.py`, `adas/tests/test_imm.py`, `adas/tests/test_eval_perception_acc.py`

---

## 5. Control & Arbitration Requirement (`CTL`)

### `REQ-CTL-001` — Bounded Lateral MPC, Longitudinal ACC, and Smooth Arbitration Fallback
- **Statement:** The control and arbitration subsystem **SHALL** track the reference lane/manoeuvre path and longitudinal speed/gap policy using Frenet lateral MPC (with LQR and Pure Pursuit fallbacks on solver failure) and string-stable ACC, while enforcing physical steering magnitude (`|delta| <= delta_max`), speed-dependent lateral acceleration (`<= 6.0 m/s²`), `0.5 s` mean lateral-jerk comfort bounds, friction-circle acceleration clamps, and rate-limited handover across control sources via a single command arbiter (`adas/arbitration/arbiter.py`).
- **Rationale:** Control commands act directly on vehicle dynamics. An unbounded MPC solution, hidden solver failure, or step discontinuity during controller fallback (`MPC -> LQR -> Pure Pursuit`) can induce unintended or excessive steering (H-01, H-02, H-03). Making `arbiter.py` the **single writer** of `ActuatorCmd` enforces all safety clamps and rate limits in one auditable chokepoint.
- **Acceptance Criteria:**
  1. Lateral MPC converges from initial offset, maintains feasibility under large offsets via soft lane bounds (`LK-01`, `LK-02`), and explicitly returns `ok=False` on solver failure rather than masking errors (`LK-03`).
  2. Source switching (`MPC -> LQR -> PP`, `ENGAGED -> DEGRADED -> MRM`) never violates the per-tick steering rate limit (`LK-04`: `test_source_switch_never_exceeds_delta_rate`).
  3. Final `ActuatorCmd` always satisfies `|delta| <= delta_max`, speed-dependent lateral acceleration bound, `0.5 s` mean lateral jerk `<= 5.0 m/s³` in nominal comfort mode (`LK-05`), and `-mu * g <= accel <= a_max` (`MON-01` M7).
  4. ACC maintains selectable time gaps `>= 0.8 s` (default `1.8 s`, sub-`2.0 s` driver notice), stop-and-go stability, string stability (`ACC-01..05`), and respects legal/curvature speed caps (`SPD-01`, `LEG-02`).
  5. MRM deceleration ramp is monotone, bounded, and holds brake at standstill (`STM-03`: `test_mrm_ramp_monotone_and_bounded`).
- **Verification Method:** `unit`, `parity`, `integration`, `CARLA`.
- **ODD Scope:** Surrogate plant + CARLA 1.0 (`SIM` and `REAL`), speeds `0–90 km/h`, curvature `|kappa| <= 0.1 1/m`.
- **Safety Relevance:** `ASIL-D` (guidance — maps to SG-01, SG-02, H-01, H-02, H-03).
- **Status Tag:** `[SIM-CARLA, not validated]`.
- **Traceability:**
  - Design: `adas/safety/docs/REQUIREMENTS_TRACE.md` (`LK-01..05`, `ACC-01..05`, `SPD-01`, `LEG-02`, `CMP-01`), `STANDARDS.md` §14
  - Code: `adas/control/lateral_mpc.py`, `adas/control/lqr.py`, `adas/control/geometric.py`, `adas/features/acc.py`, `adas/features/speed_planner.py`, `adas/safety/envelope.py`, `adas/arbitration/arbiter.py`
  - Tests: `adas/tests/test_mpc.py`, `adas/tests/test_lateral_baselines.py`, `adas/tests/test_longitudinal.py`, `adas/tests/test_handover.py`, `adas/tests/test_lat_jerk_speed.py`, `adas/tests/test_features_regulatory.py`, `adas/tests/test_compliance.py`

---

## 6. Real-Time Performance Requirement (`PERF`)

### `REQ-PERF-001` — Real-Time 20 Hz Control Loop Latency Budget
- **Statement:** On the reference simulation workstation (NVIDIA RTX 3080 Ti 12 GB running CARLA 1.0 concurrently), the `adas` online **REAL** tick pipeline **SHALL** complete with `p99 < 45 ms` (within the `50 ms` 20 Hz frame period; stretch goal `< 25 ms` post-native migration) and deterministic loop jitter `p99 - p50 < 5 ms` (native target), while the surrogate CPU pipeline **SHALL** complete with `p99 < 45 ms` in automated profiling.
- **Rationale:** Control stability and AEB stopping distance degrade linearly with unmodeled loop latency; sustained overruns above `dt = 50 ms` trigger Monitor **M5** (`n_overrun = 3` consecutive overruns -> `DEGRADED`/`MRM`). In current Python **REAL** runs, loop `p99` is `~75–85 ms` (`docs/design/CPP_RUST_MIGRATION.md` §1), which directly motivates Phase 1 of the C++ TensorRT migration (lane U-Net + PointPillars) and async/parallel execution.
- **Acceptance Criteria:**
  1. REAL CARLA 1.0 full-stack loop latency: `p99 < 45 ms` (leaving `>= 5 ms` headroom inside the `50 ms` 20 Hz tick; stretch `< 25 ms`).
  2. Per-stage p99 targets align with `docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md` §3.3 (critical path `~32 ms`, end-to-end incl. 1-frame sensor lag `< 80 ms`) and `docs/design/CPP_RUST_MIGRATION.md` §5.
  3. Surrogate CPU tick profiler (`tools/profile_loop.py`) executes cleanly in CI and reports `p99 < 45 ms`.
  4. VRAM usage stays strictly within the `12 GB` GPU budget alongside a single CARLA 1.0 server (no OOM).
- **Verification Method:** `analysis` (`tools/profile_loop.py`, Google Benchmark), `CARLA` (per-run latency telemetry in `docs/reports/`).
- **ODD Scope:** Reference RTX 3080 Ti 12 GB workstation running single CARLA 1.0 server (`-RenderOffScreen -nosound -quality-level=Low`), 20 Hz synchronous tick (`dt = 0.05 s`).
- **Safety Relevance:** `ASIL-B` (guidance — maps to H-13, TC-07, Monitor M5 overrun).
- **Status Tag:** `[SIM-CARLA, not validated]` — **OPEN MISS** on Python REAL (`~75–85 ms` vs `< 45 ms`); targeted for closure in C++/Rust Migration Phase 1.
- **Traceability:**
  - Design: `docs/design/ROADMAP.md` (Stream 1 Step 3, Stream 4), `docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md` §3.3, `docs/design/CPP_RUST_MIGRATION.md` §1, §5, §6
  - Code / Tools: `tools/profile_loop.py`, `adas/safety/monitors.py` (M5 overrun)
  - Tests: `adas/tests/test_sdlc_gates.py`, `adas/tests/test_stack_wiring.py` (`test_m5_counts_a_real_overrun_only_when_measuring`), `adas/tests/test_p6_faults.py` (`test_latency_nominal_continues_and_budget_stops`)
