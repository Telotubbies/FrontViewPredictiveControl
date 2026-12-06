# Requirements Specification

Phase 0 · 2026-11-25 · Status: **PROPOSED**. These requirements are not yet approved by the technical decision-maker.

## Conventions

- **Keywords.** SHALL means mandatory and SHOULD means recommended, in the RFC 2119 sense.
- **Verification methods.**
  - **T**: automated test (unit or closed-loop sim).
  - **A**: analysis or derivation.
  - **I**: inspection or code review.
  - **D**: demonstration, i.e. a recorded run.
- **No requirement may be marked complete without its verification method having passed** (PM rule).
- **Frames and units.** CARLA/UE left-handed: x forward, y right, z up, yaw positive clockwise seen from above. SI units. The ego vehicle frame has its origin at the rear-axle centre unless stated otherwise.
- **Targets.** Numeric targets are engineering targets chosen for this project, not values taken from a standard. Where a standard exists it is cited, and where its content has not been verified that is stated explicitly. See RESEARCH_BIBLIOGRAPHY.md.

### Lane-keeping metrics

- `e_y` is the lateral offset of the vehicle reference point from the ego-lane centreline, computed from CARLA map ground truth, with the oracle used only for evaluation.
- The vehicle body is assumed to be about 1.9–2.1 m wide (the exact width of `vehicle.lincoln.mkz` is UNVERIFIED and must be read from `bounding_box`).
- A 3.5 m lane therefore leaves a lateral margin of about 0.7–0.8 m on each side.

## 1. Simulation and execution (SIM)

| ID | Requirement | Ver. |
|---|---|---|
| SIM-01 | The system SHALL run CARLA in synchronous mode with `fixed_delta_seconds = Δt_sim`, where Δt_sim ∈ {0.05, 0.025} s, and SHALL restore the previous settings on exit. | T, I |
| SIM-02 | All control-relevant time SHALL be simulation time (`WorldSnapshot.timestamp.elapsed_seconds`), never wall-clock time. | I, T |
| SIM-03 | Each control cycle SHALL consume sensor data stamped with the current `frame` id, or explicitly flag the data as stale. | T |
| SIM-04 | Given the same seed, map, spawn point, scenario and software version, two runs SHALL produce ego trajectories that agree to within 1e-3 m (bit-identical is the goal). | T |
| SIM-05 | When traffic is used, the Traffic Manager SHALL run in synchronous mode with a fixed random seed. | I, T |
| SIM-06 | The map, vehicle blueprint, sensor rig and `post_process_profile` SHALL come from configuration and be recorded in run metadata. | I |
| SIM-07 | The system SHALL verify that the CARLA client and server versions match and SHALL refuse to start if they do not. | T |

## 2. Perception (PER)

| ID | Requirement | Ver. |
|---|---|---|
| PER-01 | The perception path under evaluation SHALL NOT read privileged simulator state (map, actors) at runtime. Privileged data SHALL be confined to an `Oracle` component used for labels, evaluation, or an explicitly configured "GT mode". | I, T |
| PER-02 | Camera intrinsics and extrinsics SHALL be derived from the spawned sensor's attributes and transform in one place. | I, T |
| PER-03 | Projecting a point from image to ground and back SHALL reproduce the pixel to within 0.5 px, and SHALL agree with CARLA's own `get_matrix` projection to within 0.05 m within 30 m on flat ground. | T |
| PER-04 | The lane estimate SHALL provide the polynomial coefficients, the valid range [x_min, x_max] in metres, the lateral offset, the heading, the curvature at the reference point, a fit-quality confidence in [0,1], and a timestamp. | I, T |
| PER-05 | Confidence SHALL reflect fit quality (residual, support length, width plausibility, temporal consistency), not pixel coverage alone. | A, T |
| PER-06 | With perception in the loop on the evaluation set (§VAL), the lane-offset estimate SHOULD have \|ê_y − e_y\| ≤ 0.15 m at the 95th percentile, and \|ψ̂ − ψ\| ≤ 1.5° at the 95th percentile. | T |
| PER-07 | Perception latency, from frame capture to lane-estimate output, SHALL be measured and logged. With Δt_sim = 0.05, the p99 SHOULD be ≤ 50 ms of compute. | T |
| PER-08 | Model training and evaluation SHALL use split-by-route or split-by-town, so that test frames are never temporally adjacent to training frames. The SHALL report N, the decision threshold, and per-condition metrics. | I, A |

## 3. Control (CTL)

| ID | Requirement | Ver. |
|---|---|---|
| CTL-01 | The vehicle parameters wheelbase L, maximum road-wheel angle δ_max and the steering curve SHALL be identified from `get_physics_control()` and measured response at startup, not hard-coded. | T, I |
| CTL-02 | There SHALL be exactly one conversion from δ [rad] to the actuator command, either a normalised steer or `VehicleAckermannControl.steer` [rad]. | I |
| CTL-03 | The MPC prediction model SHALL be expressed in the path (Frenet) error coordinates (e_y, e_ψ), with the reference curvature κ(s) along the horizon. | A, I |
| CTL-04 | The MPC SHALL enforce \|δ\| ≤ δ_max, \|δ̇\| ≤ δ̇_max, a_min ≤ a ≤ a_max, and the jerk limit, as hard constraints, plus a soft constraint \|e_y\| ≤ e_y,max with slack. | T, I |
| CTL-05 | The MPC SHALL check solver status and SHALL treat non-convergence or exceeding the time budget as a failure. | T |
| CTL-06 | The MPC solve time p99 SHALL be ≤ 0.5·Δt_ctrl, and the maximum SHALL be ≤ Δt_ctrl, measured over the validation campaign. | T |
| CTL-07 | Switching the active lateral controller (MPC ↔ fallback) SHALL be bumpless: \|Δδ_cmd\| at the switch ≤ δ̇_max·Δt_ctrl. | T |
| CTL-08 | No post-optimisation filter SHALL be applied to the command unless the filter is included in the prediction model. | I, A |
| CTL-09 | In closed loop on the evaluation routes with GT perception (controller-only evaluation): RMS(e_y) ≤ 0.20 m, max\|e_y\| ≤ 0.50 m on straights and on curves with R ≥ 50 m, at v ≤ 60 km/h; lateral acceleration ≤ 3 m/s² for comfort. | T |
| CTL-10 | The same closed-loop criteria SHALL be reported with camera perception. The acceptance thresholds are RMS(e_y) ≤ 0.30 m and max\|e_y\| ≤ 0.70 m, which still keeps the body inside a 3.5 m lane. | T |
| CTL-11 | Longitudinal control SHALL track v_ref with steady-state error ≤ 0.5 m/s, and SHALL respect the lateral-acceleration speed limit v ≤ sqrt(a_y,max / \|κ\|). | T, A |

## 4. State management (STM)

| ID | Requirement | Ver. |
|---|---|---|
| STM-01 | The system SHALL have one explicit supervisory state machine, with the states defined in STATE_CONTROL_DESIGN.md. | I |
| STM-02 | Every transition SHALL have an explicit guard, and every guard SHALL be evaluated on data with a known age. | I, T |
| STM-03 | At any instant exactly one supervisory state SHALL be active (mutual exclusion), and the state SHALL be logged on change, together with the reason. | T |
| STM-04 | From any state, a detected fault SHALL reach a safe state (MRM or SAFE_STOP) within T_react ≤ 0.2 s of sim time. | T, A |
| STM-05 | (Liveness) From DEGRADED, the system SHALL reach either ENGAGED, when the condition clears with hysteresis, or MRM, within T_degraded,max. | T, A |
| STM-06 | Each feature's sub-state (ACC, AEB, LDW, TJA, LCA, recovery) SHALL be owned by its feature, and SHALL be enabled or inhibited only by the supervisor. | I |

## 5. Arbitration and safety (ARB, SAF)

| ID | Requirement | Ver. |
|---|---|---|
| ARB-01 | There SHALL be exactly one actuator command written per simulation tick, from exactly one component (the arbiter). | T, I |
| ARB-02 | Priority SHALL be MRM/SAFE_STOP > AEB > safety envelope > recovery > ACC/TJA > nominal (MPC). No lower-priority source may override the braking of a higher-priority one. | T |
| SAF-01 | Every exception in perception, control or ADAS SHALL be surfaced as a fault event. Silent fallback is forbidden. | I, T |
| SAF-02 | A watchdog SHALL monitor sensor frame age, lane-estimate age, controller output age, solver status and loop overrun. Each monitored item SHALL have a threshold and a defined reaction. | T |
| SAF-03 | AEB SHALL brake with a TTC- and distance-based policy, latch until v = 0 or the threat clears with hysteresis, and SHALL NOT be released by any lower-priority function. | T |
| SAF-04 | The safety envelope SHALL limit \|δ\|, \|δ̇\|, lateral acceleration and speed, in consistent units. | T, I |
| SAF-05 | The minimal risk manoeuvre (MRM) SHALL decelerate at a_mrm (proposed −3 m/s²) while holding the lane on the last valid estimate (or the oracle in GT mode), down to standstill. | T |
| SAF-06 | Documents SHALL NOT claim ISO 26262 / ISO 21448 compliance. Safety analyses SHALL be labelled "informed by" those standards. | I |

## 6. ADAS functions (ADS)

| ID | Requirement | Ver. |
|---|---|---|
| ADS-01 | ACC SHALL maintain a time gap τ_h (proposed 1.8 s, range 1.0–2.5 s), with a standstill distance d_0 ≈ 4 m. | T |
| ADS-02 | LDW SHALL warn when the predicted time to line crossing is below TLC_th (proposed 1.0 s) and the turn indicator is off, with hysteresis. | T |
| ADS-03 | Each ADAS function SHALL declare whether it uses perception or oracle inputs. Results obtained with oracle inputs SHALL be labelled "oracle". | I |
| ADS-04 | BSW/LCA, TSR and TJA SHALL be inhibited or degraded according to the supervisor state. | T |

## 7. Telemetry, software, validation (TEL, SWE, VAL)

| ID | Requirement | Ver. |
|---|---|---|
| TEL-01 | Every tick SHALL log: frame id, sim time, supervisor state, the active controller, the solver status and time, the commands, ê vs the oracle e, the confidence and the fault flags. | I, T |
| TEL-02 | Telemetry SHALL NOT block the control loop: it SHALL run asynchronously with a bounded queue and count dropped samples. | T |
| SWE-01 | There SHALL be one main loop. The orchestrator/node design or the monolithic loop SHALL be chosen, and the other removed. | I |
| SWE-02 | Configuration SHALL be the single source of tuning. There SHALL be no shadow constants in code, and every config key SHALL have a consumer, enforced by a test. | T, I |
| SWE-03 | CI SHALL run all unit tests, plus a headless closed-loop regression test against a kinematic or CARLA-free plant model. | I |
| SWE-04 | Source files SHOULD stay at or below 800 lines. Exceptions SHALL be justified. | I |
| VAL-01 | The validation campaign SHALL cover the scenario catalogue in USE_CASE_CATALOG.md, across ≥ 3 maps (Town04_Opt, Town10HD_Opt, plus one of Town05_Opt or Town06_Opt), ≥ 3 weather and lighting conditions, and ≥ 5 seeds per scenario. | D, T |
| VAL-02 | Results SHALL be reported with mean, p95, max and the number of runs, and SHALL separate oracle-perception results from camera-perception results. | I |
| VAL-03 | Simulation-only evidence SHALL be labelled as such. No real-world performance claims SHALL be made. | I |
