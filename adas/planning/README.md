# Tactical behaviour planning (`adas/planning`)

**Status: `[SIM-SURROGATE]`.** Every threshold in this package is a PROPOSED surrogate value.
Nothing here is a validated calibration, and nothing here claims parity with a commercial system.

The regulation-derived numbers below are **design targets**: the logic is *aligned with* the cited
rule text and is **never** a claim of compliance, certification or type approval. Where a rule
gives no single number, the value is marked PROPOSED.

The package adds the tactical layer the stack did not have: it decides *which lane* the ego
should occupy and *when*, then generates a smooth lateral reference for the existing MPC. It
does not steer, brake or arbitrate; those stay with `control/` and `arbitration/`.

| File | Contents |
|---|---|
| `behavior.py` | Pure statechart `behavior_step(inputs, memory, cfg) -> (BehaviorOutput, memory)` |
| `lane_change.py` | Quintic (minimum-jerk) lateral reference `e_y_ref(t)`, its derivatives, and the a_y budget |
| `signals.py` | Pure `signal_step(...)`: stop at red/yellow on simulator truth, as a kinematic demand (arbiter source `SIGNAL`) |
| `rules.py` | `RulesConfig`: jurisdiction rules (overtake side, solid lines, legal speed datum) |
| `adas/tests/test_planning.py` | Gap acceptance, quintic, statechart and closed-loop tests |
| `adas/tests/test_planning_rules.py` | Boundary tests for every regulatory design target |

## What it does

* **Overtake** a slower lead: after the lead has been more than `dv_ot` below `v_set` for
  `t_ot`, and the target-lane gap is acceptable, signal (`PREPARE_LC`), then change lane.
  A system-initiated change only goes toward the jurisdiction's overtake side.
* **Driver-initiated lane change**: a turn indicator requests the same sequence, on either side.
* **Signal timing**: the lateral motion starts only after `t_prepare` seconds *and* `d_signal_min`
  metres of signalling; a request that cannot start within `t_abort` is cancelled back to `KEEP`.
* **Abort** a lane change if the target-lane gap becomes unsafe mid-manoeuvre (or the supervisor
  leaves `ENGAGED`); the reference returns to the origin lane. Aborts are never blocked by a
  solid-line flag: a committed manoeuvre must be able to finish.
* **Evade** a stopped/slow obstacle only when AEB alone cannot stop (required deceleration above
  `a_max_brake`) and an adjacent lane gap is acceptable; otherwise stay in lane and leave the
  braking to AEB. Evade keeps its own higher lateral limit `a_y_evade`.

## State diagram

```mermaid
stateDiagram-v2
    [*] --> KEEP
    KEEP --> PREPARE_LC: overtake (slow lead held >= t_ot, gap safe,<br/>quintic fits t_max, correct side, no solid line, rear range >= 55 m)<br/>or driver indicator; ENGAGED
    PREPARE_LC --> LANE_CHANGE: t_prepare AND d_signal_min met, gap still safe
    PREPARE_LC --> KEEP: gap unsafe / not ENGAGED / refused (quintic > t_max) / t_abort elapsed
    LANE_CHANGE --> KEEP: manoeuvre complete (lane += direction, indicator off)
    LANE_CHANGE --> ABORT_LC: gap unsafe / not ENGAGED
    ABORT_LC --> KEEP: back at the origin lane
    KEEP --> EVADE: required decel > a_max_brake<br/>and adjacent lane gap safe
    PREPARE_LC --> EVADE: same emergency condition
    EVADE --> KEEP: manoeuvre complete (lane += direction)
```

`EVADE` is committed: it is not aborted mid-manoeuvre, and after it the stack keeps the new
lane (no automatic return to the origin lane). This is a stated simplification.

## Model and conventions

CARLA-style left-handed frame, the same convention as the rest of the stack: **x forward, y
RIGHT, psi clockwise**. `e_y > 0` means the ego is right of the lane centre and `kappa > 0` is a
right-hand curve.

* Lanes are parallel offsets of the reference path with lane width `W` (PROPOSED 3.5 m).
  Lane index `k` means lateral offset `k W` from the path centreline, so **`+1` is the lane on the
  right** and manoeuvre direction `+1` moves the ego right.
* The ego's start lane is index 0 (the reference path). The ego lane index lives in
  `BehaviorMemory.lane` and advances when a change completes. `target_offset` is
  `lane * W` in metres and can be fed to the MPC as the absolute `e_y` reference.
* Objects are road-frame boxes: rear-bumper station `s_rear`, centre lateral offset `l`, speed
  `v`, acceleration `a`, length and width. Object lane = `round(l / W)`. The straight-road
  longitudinal model is used (the same simplification as the rest of the surrogate stack).
* Supervisor permission: the caller passes `engaged = (supervisor state is ENGAGED)`. New lane
  changes are not started in any other state. An in-progress `LANE_CHANGE` aborts when
  permission is lost; `ABORT_LC` and `EVADE` finish.

## Gap acceptance

For the nearest front and nearest rear object in the target lane:

**1. RSS-style safe distance** (front and rear, one assumed braking capability `b` for both):

```
d_safe = v_r rho + 0.5 a_max rho^2 + (v_r + rho a_max)^2 / (2 b) - v_f^2 / (2 b)
```

This is RSS (Shalev-Shwartz et al., 2017, arXiv:1708.06374) written down as implemented.
**This is not a claim of RSS compliance.**

**2. UN R79 Category C critical rear distance** (rear object only) — *aligned with UN R79 Cat C
(not certified)*:

```
S_critical = dv t_B + dv^2 / (2 a) + v_ego t_G,     dv = max(0, v_rear - v_ego)
a = 3 m/s^2      t_B = 0.4 s      t_G = 1 s
```

The linear and quadratic closing terms only apply while the rear object is closing (`dv > 0`); a
rear object that is not closing leaves the `v_ego t_G` time-gap term. The formula is in the
`r79_s_critical` docstring with its source.

**3. TTC**: `gap / (v_rear - v_front) >= ttc_min`, with `TTC = +inf` when nothing is closing.

**4. Rear detection range**: a *system-initiated* lane change requires
`cfg.rear_sensing_range >= 55 m` (`R79_MIN_REAR_RANGE`, UN R79 Cat C minimum rear range). A
driver-initiated request is not gated by it: the driver has the mirrors, the system does not.

A gap is accepted iff no object is alongside **and** the front check passes **and** the rear check
passes (`d_safe` **and** `S_critical` **and** TTC). Gap acceptance is therefore RSS AND R79 AND
front gap, never one instead of the other.

## Indicator timing

| Requirement | Implementation | Status |
|---|---|---|
| indicator on >= 3 s before the lateral motion | `t_prepare = 3.0 s` | aligned with UN R171 00 series (not certified) |
| lateral movement starts >= 1 s after the indicator | implied by the 3 s minimum | aligned with UN R79 Cat C (not certified) |
| signal >= 30 m before changing direction | `d_signal_min = 30 m`, measured as the station travelled while signalling | aligned with Thai Land Traffic Act B.E. 2522 s.36 (not certified) |
| cancel if the manoeuvre has not started within 7 s | `t_abort = 7.0 s`, returns to `KEEP` | aligned with UN R171 (not certified) |
| manoeuvre completes in < 5 s | `lc.t_max = 5.0 s`; the change is refused if the quintic needs longer | aligned with UN R79 Cat C (not certified) |
| indicator off <= 0.5 s after completion | `indicator_cmd` is `NONE` on the completion tick (0 s) | aligned with UN R171 (not certified) |

Lateral motion cannot start earlier than *both* minima: the time rule alone is not enough at low
speed (at 8 m/s, 3 s is only 24 m, so the manoeuvre waits for 30 m ≈ 3.75 s).

`BehaviorOutput.indicator_cmd` is a `Side` (`NONE` / `LEFT` / `RIGHT`): `RIGHT` for direction
`+1`. It is lit in `PREPARE_LC`, `LANE_CHANGE` and `EVADE`, points back toward the origin lane in
`ABORT_LC` (PROPOSED), and is `NONE` in `KEEP`. A driver-held indicator that was cancelled by
`t_abort` is re-requested on the next tick (stated simplification: the planner does not latch a
"rejected" state).

## Lateral reference and the a_y budget

`lane_change.py` generates

```
e_y_ref(t) = e0 + (e1 - e0) (10 tau^3 - 15 tau^4 + 6 tau^5),  tau = (t - t0) / T
```

with zero lateral speed and acceleration at both ends and peak second derivative `5.7735 / T^2`,
so

```
T = max(t_min, sqrt(5.7735 |e1 - e0| / a_y_max))
```

keeps the planned peak lateral acceleration at or below `a_y_max`.

For a **lane change** the manoeuvre component gets only the *additional* allowance
`a_y_lc = 1.0 m/s^2` (previously 1.5). The lane-curvature demand is accounted separately:

```
lane_curvature_ay(v, kappa) = v^2 |kappa|
lane_change_ay_limit(v, kappa) = v^2 |kappa| + a_y_lc          # total budget
total_lateral_accel(plan, v, kappa) = v^2 |kappa| + |plan.peak_ay|
```

`plan_lane_change_checked(t0, e0, e1, v, kappa, cfg)` builds the plan, refuses it (`None`) when
`T > t_max`, and verifies `total_lateral_accel <= lane_change_ay_limit`, so the total planned
`|a_y|` stays inside `v^2 |kappa| + 1.0 m/s^2` — *aligned with UN R79 Category C (not certified)*.
A **lane change whose quintic would need more than 5 s is refused**, not shortened.

**`EVADE` keeps its own higher limit `a_y_evade = 4.0 m/s^2`** (below the stack envelope 6.0) and
is not bound by the lane-change budget or by the 3 s / 30 m / 5 s indicator envelope: it is an
emergency manoeuvre, signalled as soon as it commits.

## Jurisdiction rules (`rules.py`)

`RulesConfig` is frozen and defaults to `jurisdiction="TH"`, `overtake_side=+1`,
`solid_line_blocks_lc=True`, `v_legal_max=90 km/h` (PROPOSED default; `MOTORWAY_KMH = 120` is
recorded from a secondary source for designated Thai motorways and is not asserted as the limit of
any specific road).

* **Overtake side**: right-hand-traffic jurisdictions overtake on the left (`-1`); Thailand keeps
  left and overtakes on the **right** (`+1`, Land Traffic Act B.E. 2522 s.44-49). A
  system-initiated change only goes toward `overtake_side`; moving back toward the origin lane
  (`lane + d == 0`) is allowed; a driver request may use either side.
* **Solid lines**: `BehaviorInputs.lane_line_solid_left/right` flag the line on each side. A line
  flagged solid on the crossed side blocks *starting* a new lane change (both system and driver
  initiated). An in-progress abort is still allowed to finish.
* `v_legal_max` is carried as a datum for the speed planner / HMI; the tactical planner does not
  enforce it.
* `rules_for("TH" | "EU")` returns the known sets; an unknown jurisdiction raises instead of
  guessing a side. `"EU"` is a PROPOSED representative of right-hand traffic, not a harmonised
  limit.

## PROPOSED thresholds

| Name | Value | Meaning |
|---|---|---|
| `lane_width` | 3.5 m | lane spacing in the parallel-lane model |
| `a_y_lc` | 1.0 m/s² | additional lateral allowance for a lane change (on top of `v^2|kappa|`) |
| `a_y_evade` | 4.0 m/s² | emergency limit (stack envelope is 6.0 m/s²) |
| `t_min` / `t_max` | 2.0 s / 5.0 s | admissible quintic duration window |
| `dv_ot` | 2.0 m/s | lead must be this much slower than `v_set` |
| `t_ot` | 1.5 s | ... sustained for this long before an overtake request |
| `v_min_ot` | 5.0 m/s | no automated overtaking below this speed |
| `x_ot_max` | 120 m | only a lead within this gap is considered |
| `t_prepare` | 3.0 s | signalling time before the lateral motion (was 1.0) |
| `d_signal_min` | 30 m | distance signalled before the lateral motion |
| `t_abort` | 7.0 s | cancel the request if the manoeuvre has not started |
| `rear_sensing_range` | 60 m | rear detection range; < 55 m forbids system-initiated changes |
| `r79_a` / `r79_t_b` / `r79_t_g` | 3 m/s² / 0.4 s / 1.0 s | UN R79 Cat C critical-distance terms |
| `a_max_brake` | 8.0 m/s² | required decel above this means AEB alone cannot stop |
| `aeb_t_sys` / `aeb_d_margin` | 0.3 s / 1.0 m | AEB latency and margin for that check |
| `rho` | 0.3 s | RSS response time |
| `a_max_rss` | 1.0 m/s² | RSS acceleration assumed during `rho` |
| `b_rss` | 3.0 m/s² | assumed braking capability of both vehicles |
| `ttc_min` | 2.0 s | minimum accepted TTC |
| `prefer_left` | true | legacy field, superseded by `rules.overtake_side` |
| `evade_prefer_right` | true | evasion side |
| `rules` | `RulesConfig()` | jurisdiction: TH, overtake right, solid lines block, 90 km/h |

## Integration (pipeline / MPC)

1. In `StackMemory`, keep `behavior_mem: BehaviorMemory`, `lc_plan: LaneChangePlan | None`.
2. Per tick, convert `ObjectTrack`s to `LaneObject`s:
   `s_rear = obs.s_front + o.x_rel`, `l = o.y_rel + obs.ego_l`, `v = obs.v + o.v_rel_x`,
   `a = o.a_x`. Call `behavior_step` with `engaged = mem.state is SupState.ENGAGED`, the lane
   curvature as `kappa`, and the solid-line flags if the map/lane estimate provides them.
3. If `out.target_offset` differs from the current plan's `offset1`, replan from the current
   plan offset at `obs.t` with `plan_lane_change_checked(..., v, kappa, cfg.lc)` for lane changes
   (so the a_y budget and the 5 s envelope are enforced in one place) and
   `plan_lane_change(..., cfg.lc.a_y_evade, cfg.lc)` for `EVADE`. Evaluate `offset_at`,
   `rate_at`, `accel_at` at `obs.t`.
4. Give the MPC a reference `(e_y_ref, e_psi_ref, kappa_ref)`:
   `e_psi_ref = atan2(v_y_ref, max(v, 0.5))`, `kappa_ref = a_y_ref / v^2`.
   Shift the tracked state (`e_y - e_y_ref`, `e_psi - e_psi_ref`) and add `kappa_ref` to the
   previewed path curvature. The existing soft bound `e_y_max` then acts around the moving
   reference.
5. Log the behaviour state, `indicator_cmd` and `e_y_ref` for metrics; the arbiter and supervisor
   are unchanged.

The planner never writes an actuator command itself.

## Assumptions

* The reference path is the ego's starting lane centreline; lane offsets are `k W`.
* Lane topology is a straight parallel-lane model: no merges, splits, lane-width changes,
  road edges, or missing lanes. Both sides are assumed to exist.
* Solid-line flags are *inputs*: the map / lane estimate must supply them; nothing here detects
  markings.
* Object lateral positions are current measurements; no prediction or lane-assignment
  hysteresis is implemented.
* Gap acceptance uses current speeds and one bounding acceleration for both objects.
* The supervisor `ENGAGED` check is evaluated with the state at the start of the tick.
* `EVADE` commits and does not return to the origin lane afterwards.
* A driver-held indicator cancelled by `t_abort` is re-requested on the next tick.
* `v_legal_max` is a recorded datum, not a planner constraint.

## NOT covered

Intersections, traffic lights, stop/yield signs, roundabouts, unprotected turns, merges and
lane ends, oncoming traffic, pedestrians crossing, cyclists, map routing/navigation, vision
perception, construction zones, emergency vehicles and platooning are **not implemented**.
This package does not provide, and must not be described as providing, compliance with UN R79,
UN R171 or the Thai Land Traffic Act, nor parity with any commercial driver-assistance or
automated-driving system.

## Tests

```
C:/Users/Gigabyte/.venvs/fvpc_adas/Scripts/python.exe -m pytest -c adas/pytest.ini \
  --rootdir . adas/tests/test_planning.py adas/tests/test_planning_rules.py -q -p no:cacheprovider
```

`test_planning.py` covers the RSS formula and safe/unsafe/boundary gaps, TTC binding, alongside
blocking, lane mapping, quintic peak acceleration and endpoint conditions, the statechart
sequence, abort on a rear-car arrival and on permission loss, the evade-versus-brake decision, and
a kinematic closed-loop overtake/abort with a first-order lateral lag.

`test_planning_rules.py` pins every design target to a numeric boundary: the a_y budget on a
curved lane, the 2.9/3.1 s and 29/31 m signalling boundaries, the 7 s abort, the refusal of a
>5 s manoeuvre, the indicator-off deadline, `S_critical` with hand-computed numbers, the 54/56 m
rear-range boundary, TH-versus-EU overtake side, solid-line blocking, and the allowed return to
the origin lane. All values are `[SIM-SURROGATE]`.

## Stop at red and yellow (`signals.py`, opt-in)

`StackConfig.signals_enabled` (default False; CARLA `run_carla --lights`) feeds `WorldObs.signals`
(light id, stop station, colour from the simulator) to `signal_step`. It returns a kinematic
deceleration that joins the arbiter's nominal minimum as `SIGNAL`; AEB and the MRM are unchanged.
All thresholds are PROPOSED: stop 2.0 m before the line, start braking at 1.5 m/s^2, a light first
seen yellow/red that would need more than 3.0 m/s^2 is passed ("go", latched per light until
green or passed; a red pass is logged as `sig_ran_red`), 80 m look-ahead.

Limits: simulator truth, not a camera detection; an Off/Unknown light gives no demand; stop line =
landmark station (about the junction entry); no right turn on red, no stop or yield signs, no junction
priority. This is a design target, not a claim of traffic-law compliance.
