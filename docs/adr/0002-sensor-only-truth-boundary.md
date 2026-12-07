# ADR-0002: Sensor-Only Truth Boundary via Hexagonal Port-Adapter Isolation

## Status

**ACCEPTED** — 2026-12-07

- **Date:** 2026-12-07
- **Owner / Approver:** Tech Lead & Safety Owner (Gate G2)
- **Change Class:** Safety / Architecture (applies to `adas/carla_bridge/`, `adas/sim/pipeline.py`, `adas/perception/`, `adas/localization/`, `adas/train/`)

---

## Context

FrontViewPredictiveControl supports two distinct evaluation configurations on CARLA 1.0 (`docs/process/SDLC.md` §4 & §8; `docs/design/ROADMAP.md`):

1. **SIM (Simulator Baseline):** Feeds simulator-derived ego state, lane projections, actor bounding boxes, and signal states (with surrogate noise) into the control, planning, and safety stack. SIM establishes the upper-bound Driving Score and completion baseline for downstream planning/control development.
2. **REAL (`--sensor-only` / "config R"):** Proves that the vehicle perceives, localizes, and drives using only onboard sensors (RGB cameras, 64-ch LiDAR, front radar, IMU, GNSS, noisy wheel-speed/steering odometry) plus an offline OpenDRIVE HD map.

A systematic audit in [`docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md`](../design/ADAS_SENSOR_ONLY_ARCHITECTURE.md) (§1) inspected `adas/carla_bridge/{world,bridge,run_carla,route_adapter,lights}.py` and `adas/sim/pipeline.py` and uncovered **22 truth-access sites**, of which **10 were distinct driving-loop truth leaks** (L1–L5, L7, L8, L19–L22):
- **Ego truth leaks (L1–L3):** `world.py` reading `get_transform()`, `get_velocity()`, `get_angular_velocity()`, `get_acceleration()`, and privileged `truth_from_carla` Frenet projection `(s, e_y, e_psi, kappa)`.
- **Object & signal leaks (L4, L5, L8, L21):** `actor_truth` exposing exact NPC/VRU state and `lights.py` calling `get_actors().filter(traffic_light)` + `get_state()`.
- **Lane & synthetic perception leaks (L7, L19, L20, L22):** `_solid_lines` querying `map.get_waypoint(ego)` at truth ego pose, synthetic ground-truth poles, surrogate `measure_lane(obs.truth.rear, ...)`, and CARLA semantic-segmentation camera oracles.

**Why simulator truth leaks invalidate ADAS claims:** If even one field inside the REAL driving loop silently falls back to simulator ground truth (for example, projecting `e_y` from `vehicle.get_transform()` or reading `traffic_light.get_state()`), closed-loop Driving Score and collision metrics measure an *oracle* rather than the perception/localization stack. Real failure modes — such as `lane_cam` 0.84 m error, YOLO/PointPillars missed cars (`recall 0.66`), depth mis-scale (`AbsRel 0.213`), or EKF drift (`0.6–1.9 m` prior to `1f55616`) — become invisible, rendering all safety and SOTIF arguments (TC-01 in `SOTIF_TRIGGERING_CONDITIONS.md`) scientifically invalid.

---

## Decision

We enforce a strict **Hexagonal Architecture (Ports & Adapters)** boundary separating the online REAL driving stack from simulator truth, guarded both **at runtime** and **statically in CI**:

1. **Online REAL Port (`SensorOnlyRig` -> `WorldObs` without truth):**
   - The driving loop under `--sensor-only` may read **only**:
     - Raw CARLA sensor callbacks (`sensor.camera.rgb`, `sensor.lidar.ray_cast`, `sensor.other.radar`, `sensor.other.imu`, `sensor.other.gnss`),
     - A noisy wheel-speed / steering-column odometry adapter (never raw `get_velocity()` passed unmodified), and
     - The **offline OpenDRIVE HD map** (static lane graph `Path` L17, static speed-limit landmarks `route_signs` L10, and static traffic-light head coordinates — indexed strictly by the **EKF-estimated pose**, never by truth pose).
2. **Runtime Fail-Fast Adapters (`adas/carla_bridge/sensor_only.py`):**
   - `LoopSession`: Wraps the CARLA session and exposes actuation (`apply_control`) while raising `TruthLeakError` on any access to `vehicle`, `map`, `collided`, or `world_truth`.
   - `GuardedWorld`: Exposes allowed scenario/offline-map hooks (`brake_lead`, `signs`) while raising `TruthLeakError` on `obs()`, `_truth`, `_all_actors`, `_solid_lines`, or `session`.
   - `ForbiddenTruth`: Sentinel placeholder replacing truth fields in `WorldObs`; any attribute lookup, indexing, iteration, numeric cast, or call immediately raises `TruthLeakError`.
3. **Isolated Side-Channels for Evaluation, Scenario Setup, and Training Labels:**
   - **Evaluation (`TruthOracle`):** Logging (`truth_gap` L14, `log_vru` L15, collision latch L16) runs strictly *after* the control tick has produced `ActuatorCmd`, inside an isolated `# ---- metrics only` section that only reads `oracle.*` and never feeds back into the loop.
   - **Scenario Setup:** Spawning NPCs, VRU triggers, and scripted lead-braking (`L6, L9, L11, L12, L13, L18`) operate strictly on the simulator environment side and are never readable by ego perception or planning.
   - **Offline Training Labels (`adas/train/`, `data/recipes/`):** Simulator ground truth (3D boxes, segmentation masks, traffic light ground truth) may be recorded offline into `~/fvpc_data` strictly as **training/validation labels**, with spawns/weather disjoint from evaluation routes and **never** collected from the 4 holdout routes (SDLC §9).
4. **Automated Architectural Fitness Tests (Gate G4):**
   - `adas/tests/test_sensor_only.py` permanently enforces both runtime proxy rejections and static source inspection (`test_drive_source_has_no_truth_calls`, `test_sensor_rig_take_does_not_read_vehicle_pose`) prohibiting tokens (`get_actors`, `get_transform`, `get_velocity`, `get_waypoint`, `get_state`, `read_ego`, `world.obs(`, `get_acceleration`, `_all_actors`, `semantic`) anywhere in the driving loop prior to `TruthOracle`.

---

## Design Principles Applied

| Principle | How It Is Applied Here | Why It Matters for FrontViewPredictiveControl |
|---|---|---|
| **Hexagonal Architecture (Ports & Adapters)** | The core ADAS domain (`perception`, `localization`, `planning`, `control`, `safety`) depends on normalized sensor/map data contracts (`adas/core/types.py`); `SIM` (`world.py`) and `REAL` (`sensor_only.py`) are interchangeable outer adapters. | Enables running the exact same MPC, AEB, RSS, and Supervisor code in surrogate physics, CARLA SIM, and CARLA REAL — and later on a real vehicle/ROS 2 bridge — without rewriting core algorithms. |
| **Dependency Inversion Principle (DIP)** | Downstream planners, controllers, and monitors depend on `LaneEstimate`, `Track`, and `Health` abstractions rather than CARLA actor/waypoint objects. | Prevents CARLA-specific APIs from leaking into `adas/control/` or `adas/safety/` (reinforcing `STANDARDS.md` §4 layer boundaries) and keeps unit tests runnable without CARLA or GPU. |
| **Fail-Fast Runtime Guards (Zero-Trust Boundary)** | `LoopSession`, `GuardedWorld`, and `ForbiddenTruth` raise `TruthLeakError` immediately upon accidental access instead of returning `None` or falling back silently. | Python is dynamically typed; a subtle duck-typed fallback to `obs.truth` would silently corrupt an entire 36-route CARLA campaign unless trapped instantly at runtime. |
| **Architectural Fitness Functions** | `adas/tests/test_sensor_only.py` inspects the driving-loop source AST/text and proxy behavior on every CI run (Gate G4). | Keeps the truth boundary invariant permanently enforced across weekly PRs and multi-agent edits instead of relying on manual code review alone. |
| **Principle of Least Privilege** | Each role (`drive` loop vs `TruthOracle` vs `train/collect.py`) receives only the minimum capability handle required for its job. | Ensures evaluation metrics and offline label collectors can use ground truth freely without exposing those handles to online driving code. |

---

## Alternatives Considered

1. **Alternative A — Code-Review Convention Only (No Runtime Guards):**
   - *Summary:* Document "do not read CARLA truth in REAL mode" in `STANDARDS.md` and rely on Tech Lead PR reviews.
   - *Why rejected:* Already failed in practice — the 2026-12-06 audit found 10 active truth leaks across bridge and pipeline modules because helper methods were reused across SIM and REAL. Under rapid multi-agent iteration, conventions without automated guards erode rapidly.
2. **Alternative B — Fork a Separate Codebase for REAL (`adas_real/`):**
   - *Summary:* Duplicate `adas/` into a standalone sensor-only package that never imports `world.py`.
   - *Why rejected:* Violates DRY and breaks the SIM-vs-REAL comparability required by `REQ-SYS-001` (`DS >= 0.9 × SIM`). Fixes to MPC, AEB, RSS, or the Supervisor would have to be double-maintained and would inevitably diverge.
3. **Alternative C — Strip Truth Out of CARLA Bridge Completely (Delete SIM Mode):**
   - *Summary:* Remove SIM mode so only sensor-only runs exist.
   - *Why rejected:* SIM mode is essential both as the quantitative upper-bound baseline (`REQ-SYS-001`) and for isolating planning/control regressions from perception noise during rapid development.

---

## Consequences

### Positive
- Guarantees that every published REAL metric (`DS`, route completion, `max|e_y|`, collisions, red-light runs) is scientifically authentic and free from simulator oracle leakage.
- Exposes real perception/localization weaknesses immediately (e.g., EKF initialization, PointPillars car recall, traffic-light classification), focusing engineering effort on genuine real-car gaps (`ROADMAP.md` Stream 2).
- Keeps offline dataset collection (`adas/train/collect.py`) and ground-truth evaluation (`TruthOracle`) ergonomic without contaminating the online driving loop.

### Negative / Trade-offs
- Adds wrapper boilerplate (`LoopSession`, `GuardedWorld`, `ForbiddenTruth`, `SensorOnlyRig`) that must be updated when legitimate new sensors or offline HD-map attributes are introduced.
- Forces temporary DS/completion drops whenever a previously hidden leak is closed (e.g., replacing ground-truth traffic lights or lane lines with real camera pipelines).

### Risks & Mitigations
| Risk | Mitigation |
|---|---|
| New helper module imported by `sensor_only.py` accesses `carla.World` indirectly | `LoopSession` and `GuardedWorld` block `world`/`session` handles at runtime; any new sensor adapter must pass through `SensorOnlyRig` and be reviewed at Gate G3. |
| Offline HD map indexed using truth pose instead of EKF pose | `GuardedWorld` blocks `get_transform`/`get_waypoint`; map matching receives EKF pose `(x, y, psi)` only (`REQ-LOC-001`). |
| Training data inadvertently leaks evaluation/holdout routes into perception models | SDLC §9 requires disjoint spawns/weather in `data/recipes/*.yaml` and strictly forbids collecting from `holdout: true` routes. |

---

## Traceability

- **Requirements:** `REQ-SYS-002`, `REQ-LOC-001`, `REQ-PER-001` (`docs/requirements/REQ_ADAS_V1.md`)
- **Safety / HARA:** `TC-01` (`adas/safety/docs/SOTIF_TRIGGERING_CONDITIONS.md`), `H-09`, `H-10`, `H-14` (`docs/safety/HARA.md`)
- **Related Design Docs:** `docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md`, `docs/process/SDLC.md` §4 & §9
- **Implementation Anchors:** `adas/carla_bridge/sensor_only.py` (`LoopSession`, `GuardedWorld`, `ForbiddenTruth`, `TruthLeakError`, `TruthOracle`, `SensorOnlyRig`)
- **Verification / Fitness Tests:** `adas/tests/test_sensor_only.py` (`test_loop_session_blocks_truth_but_allows_actuation`, `test_guarded_world_blocks_obs_and_actor_lists`, `test_forbidden_truth_placeholder_raises_on_any_use`, `test_drive_source_has_no_truth_calls`, `test_sensor_rig_take_does_not_read_vehicle_pose`)
- **SDLC Gates:** G2 (Safety & Architecture), G3 (Review), G4 (CI Fitness Tests), G5 (REAL CARLA Validation)
