# ADAS Implementation Plan: new math-first stack

Status: **PLAN**, 2026-11-25. Written before any code, as the user asked ("plan and develop as carefully as possible, first").

## 0. User direction this plan follows (2026-11-25)

| # | Direction |
|---|---|
| D1 | The goal is **FULL ADAS**. |
| D2 | Drive the work by **mathematics and algorithms**, with AI assistance. |
| D3 | **Do not use the old code.** Build fresh. Existing `src/` stays untouched, as reference only. |
| D4 | **Do not use drive B.** The only CARLA 1.0 server found is on B:, so tonight's development is **CARLA-free**. It runs against a deterministic plant simulator written here. The CARLA adapter is a later milestone (M9) and needs the user's go-ahead on where CARLA should run from. |
| D5 | Delegate review to `opencode`. |
| D6 | Plan thoroughly before developing. |

Engineering rules (from the user's global rules):
- Write tests first.
- Use immutable data (frozen dataclasses).
- Keep files at ≤ 400 lines where practical and functions at ≤ 50 lines.
- Use no magic numbers: every threshold lives in a config dataclass with units.
- Handle errors explicitly. No silent fallback.

## 1. What "done" means for tonight, honestly stated

The deliverable is a **verified algorithmic core of a full ADAS stack**, closed-loop tested on a surrogate plant:

- the plant has deliberate model mismatch;
- it includes actuator lag and sensor noise;
- results are labelled **[SIM-SURROGATE]**.

This is **not** CARLA evidence and **not** real-world evidence (VAL-03). The CARLA adapter, camera perception and the DSUNet retraining are out of tonight's scope.

## 2. Package layout (new, top-level `adas/`, untracked)

```
adas/
  core/        types.py   frozen dataclasses (VehicleParams, EgoState, PathPoint, LaneEstimate,
                          ObjectTrack, LongitudinalCmd, LateralCmd, ActuatorCmd, Health)
               mathutil.py wrap_angle, sat, rate_limit, finite checks
  road/        path.py    arc-length polyline reference path: κ(s), ψ(s), projection → Frenet (s, e_y, e_ψ)
               tracks.py  generators: straight, arc, clothoid, S-curve, lane-change, highway loop
  vehicle/     kinematic.py  kinematic bicycle (controller model), exact ZOH error model
               plant.py      SURROGATE PLANT: dynamic bicycle, linear tyres, first-order steer lag,
                             rate limit, longitudinal lag, drag, friction-limited braking
  control/     lqr.py        DARE-based LQR + feed-forward (oracle for MPC tests)
               lateral_mpc.py  LTV-MPC in Frenet error coordinates, condensed QP, OSQP, soft e_y
               pure_pursuit.py, stanley.py   fallbacks (sign conventions per maths doc §0)
               speed_planner.py  v_ref = min(v_set, v_limit, sqrt(a_y,max/|κ|) over preview), jerk-limited
               longitudinal.py   PI + feed-forward acceleration tracking
  adas/        acc.py   constant-time-gap ACC with target selection, standstill (Stop&Go)
               aeb.py   staged FCW / partial / full braking on TTC and required decel, latched
               ldw.py   time-to-line-crossing (TLC) warning with hysteresis
               lka.py   lane-keeping torque-overlay mode (lateral source when driver-in-loop)
               bsw.py   blind-spot zone occupancy, LCA inhibit
               tsr.py   speed-limit sign → v_limit (from the object list)
  safety/      monitors.py  watchdog monitors M1–M8 (pure functions)
               envelope.py  |δ|, |δ̇|, a_y, v, a, jerk clamps (one unit system: radians, SI)
  supervisor/  statechart.py  table-driven hierarchical SM (states S0–S7, transitions T1–T13)
  arbitration/ arbiter.py     priority composition, min-accel rule, bumpless transfer, single writer
  sim/         sensors.py   noisy lane/object measurements from ground truth (oracle + noise model)
               scenario.py  scenario definitions (actors, events, fault injections)
               runner.py    deterministic fixed-step closed loop
               metrics.py   RMS/p95/max e_y, a_y, jerk, TTC_min, collisions, state log, LTL checks
  config.py    all tunables as frozen dataclasses with units, plus YAML loading
tests/adas/    one test module per module, plus closed-loop scenario tests
```

**Dependencies:** numpy, scipy (`solve_discrete_are`), osqp, pyyaml, pytest and hypothesis. Nothing comes from the old `src/`.

## 3. Interfaces (contracts)

All positions are in metres and all angles in radians, in the CARLA left-handed convention. Time is the simulation time in seconds.

| Type | Fields |
|---|---|
| `EgoState` | x, y, ψ, v, a, δ, t |
| `LaneEstimate` | c0..c3 (vehicle frame y(x)), x_min, x_max, e_y, e_ψ, κ, width, confidence ∈ [0,1], t_meas, valid |
| `ObjectTrack` | id, x_rel, y_rel (vehicle frame), v_rel_x, v_rel_y, length, width, kind ∈ {vehicle, pedestrian, sign}, speed_limit?, t_meas |
| `LateralCmd` | δ, source ∈ {MPC, PP, STANLEY, HOLD, RECOVERY}, ok, diag |
| `LongitudinalCmd` | a, source ∈ {SPEED, ACC, AEB, MRM, ENVELOPE, FAULT}, ok |
| `ActuatorCmd` | δ, a, hand_brake. This is the only thing written to the plant: **one per tick** (ARB-01). |
| `SupervisorOutput` | state, enabled feature set, reason, t_in_state |

**Contract rules**
- Every component is a pure function `step(prev_state, inputs, cfg) -> (new_state, output)`, so no hidden mutation.
- A component never raises into the loop. Exceptions are caught at the component boundary and converted into a `FaultEvent`, which is logged and fed to the supervisor (SAF-01).

## 4. Milestones, acceptance tests and order

Each milestone runs in three steps: tests first (RED), then the implementation (GREEN), then cleanup. `pytest` must be green before the next milestone starts.

| M | Content | Acceptance (all automated) |
|---|---|---|
| M1 | core + road | Projection matches the analytic result on an arc (R = 50 m) to 1e-6 m; κ of the arc to within 1 %; sign tests: a point to the right gives e_y > 0, and heading clockwise of the tangent gives e_ψ > 0 |
| M2 | vehicle models + plant | Kinematic yaw rate equals v·tanδ/L exactly. The ZOH discrete model matches RK4 integration of the linear model to 1e-9. The plant's steady-state cornering matches the understeer-gradient formula. The plant converges to the kinematic model as cornering stiffness → ∞. |
| M3 | LQR, PP and Stanley | DARE closed-loop eigenvalues lie inside the unit circle for v ∈ [2, 30] m/s. Every controller converges to zero e_y from a 1 m offset on a straight path, closed loop on the plant. The sign of δ is correct for left and right offsets. |
| M4 | LTV-MPC | Unconstrained MPC equals LQR to 1e-4 rad, with the terminal cost set to the DARE solution P. Constraints hold: \|δ\| ≤ δ_max and \|Δδ\| ≤ δ̇_max·Δt in every solve. Solver status is checked, and a forced failure returns ok = False. Solve time p99 < 5 ms on this PC (measured, not assumed). |
| M5 | Speed planner, longitudinal, ACC, AEB | Curve speed respects a_y ≤ a_y,max on the arc. PI steady-state error is < 0.1 m/s on the plant with drag. **ACC:** the gap converges to d0 + τ_h·v; the string-stability transfer-function magnitude is ≤ 1 at all frequencies (computed). **AEB:** no collision for a stationary lead at 50 km/h; latch holds until v < 0.1. FCW fires before braking. |
| M6 | LDW, LKA, BSW, TSR | **LDW:** TLC is computed analytically for a constant drift; it warns at TLC < 1.0 s and stays silent when the indicator is on; hysteresis prevents chatter. BSW zone occupancy is correct, and LCA is inhibited. TSR sets v_limit. |
| M7 | Monitors, envelope, statechart, arbiter | Exhaustive table tests over every state × guard combination. Mutual exclusion holds. MRM latch: no MRM→ENGAGED path. Single writer: exactly one ActuatorCmd per tick. AEB is never overridden (min-accel). Bumpless transfer: \|Δδ\| at the switch ≤ δ̇_max·Δt. |
| M8 | Scenarios, runner, metrics, campaign | **Scenario catalogue:** lane keep on straight/arc/S-curve at 30, 50 and 60 km/h; lead stopped, lead braking and cut-in; ACC follow; sensor dropout leading to DEGRADED and then MRM; solver-failure injection; lane-departure drift leading to LDW. Each scenario runs over ≥ 5 seeds. Pass and fail use the REQUIREMENTS thresholds, computed on the surrogate. The LTL properties P1–P8 and L1–L4 are checked on every run log. |
| M9 (later, needs approval) | CARLA 1.0 adapter (sync mode, frame-aligned, oracle lane from map) | Out of tonight's scope (D4) |

## 5. Surrogate plant: deliberate mismatch versus the controller model

**Controller model:** the kinematic bicycle.

**Plant (`vehicle/plant.py`):**
- dynamic bicycle model with linear tyres (C_f, C_r, m, I_z, l_f, l_r);
- steering first-order lag with τ_δ = 0.1 s and a rate limit of 0.6 rad/s;
- longitudinal first-order lag of 0.25 s;
- drag and rolling resistance;
- braking capped at μg.

The initial parameters are "midsize sedan" values. Because no CARLA identification is available tonight, the parameters are swept to show robustness **[SIM-SURROGATE]**:

| Parameter | Sweep |
|---|---|
| Cornering stiffness | ×0.6 to ×1.4 |
| τ_δ | 0.05 to 0.2 s |
| Mass | ±20 % |

**Low-speed handling.** Below 1 m/s the plant blends to the kinematic model, which avoids the 1/v singularity of the tyre model [R02].

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Results on the surrogate do not transfer to CARLA Chaos | Labelled as such. Robustness sweep. CARLA identification is planned in M9. |
| An LTV-MPC tuned to the surrogate overfits it | Bryson-rule weights; the same weights are used across the whole sweep |
| OSQP is not installable | scipy fallback: a box- and rate-constrained QP solved with `scipy.optimize` (SLSQP), flagged as slow |
| Scope creep ("full ADAS" is very large) | Only the features listed in M5 and M6. LCA execution (a lane-change trajectory) uses the Werling quintic [R16] only if time remains. |
| Hidden mismatch with the requirements doc | Every test names the requirement ID it verifies, which keeps the traceability matrix generable |

## 7. Review gates

1. After M4 and after M8, `opencode` performs an independent review (read-only, try-to-disprove).
2. Before the hand-back, the lead runs the full suite plus coverage, and lists every assumption still UNVERIFIED.
3. **Nothing is committed to git.** The user reviews in the morning.
