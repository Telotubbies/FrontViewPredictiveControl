# adas.compliance

Regulatory-style checks over one simulation run. **[SIM-SURROGATE]**

This package encodes *design targets read from regulation text* and evaluates them on a logged
surrogate run. It is **not** a compliance module and produces **no type-approval evidence**.
Passing every check here says only that this surrogate run stayed inside the stated design
targets; it says nothing about UN R79, UN R152, UN R171, ISO 15622, EU 2021/646 or any other
regulation, and no test procedure, tolerance or measurement chain from those texts is reproduced.

## Usage

```python
from adas.compliance import evaluate_all, log_columns

cols = log_columns(run_log)          # {column: np.ndarray} from adas.sim.runner.RunLog
for result in evaluate_all(cols, v_legal_max=30.0):
    print(result.name, result.status.value, result.value)
```

A log is any mapping `{column: np.ndarray}`. Every check reads only the columns it needs and
returns `NOT_APPLICABLE` (with a reason in `detail`) when one is missing - it never invents a
value. `speed_cap` is `NOT_APPLICABLE` unless the caller supplies `v_legal_max`.

## Lane-change window

A **lane-change window** is a maximal run of consecutive ticks with `beh == "LANE_CHANGE"`
(the behaviour planner's committed manoeuvre). Its direction is `beh_dir` when logged, else the
sign of the net `e_y_ref` change across the window. The lateral motion starts at the window's
first tick. Leads are measured on the logged `t` column; one-sample (one tick) resolution applies.

## Checks

| check | definition and limit | columns | source |
|---|---|---|---|
| `lat_accel` | peak `|a_y|` over the run <= 3.0 + 0.3 m/s^2 | `a_y` | UN R79 rev4 lateral-acceleration target, as read |
| `lat_jerk_0p5s_avg` | for every 0.5 s window, `|mean d a_y/dt|` <= 5 m/s^3 (window mean = endpoint difference) | `t`, `a_y` | UN R79 rev4 / UN R171 lateral jerk, as read |
| `lc_a_y_above_curvature` | inside LANE_CHANGE windows, `|a_y| - v^2|kappa|` <= 1.0 m/s^2 | `beh`, `a_y`, `v`, `kappa` | UN R79 Cat C lane-change allowance, as read |
| `indicator_before_lateral_r171` | indicator >= 3.0 s before the lateral motion | `beh`, `indicator_cmd`, `t` (+`beh_dir`/`e_y_ref`) | UN R171 00 series, as read |
| `indicator_before_lateral_r79` | indicator >= 1.0 s before the lateral motion | same | UN R79 Cat C, as read |
| `lc_duration` | every LANE_CHANGE window <= 5.0 s | `beh`, `t` | UN R79 Cat C (< 5 s), as read |
| `indicator_off_after_lc` | the same-side lamp is off <= 0.5 s after the window | `beh`, `indicator_cmd`, `t` | UN R171, as read |
| `aeb_fcw_lead` | every PARTIAL/FULL onset >= 0.8 s after the first FCW sample | `t`, `aeb`, `fcw` (+ optional `fcw_lead_unavoidable`) | UN R152 5.2.1.1, as read |
| `aeb_decel` | peak deceleration actually achieved while FULL >= 5 m/s^2 | `aeb`, `a` | UN R152 design target, as read |
| `speed_cap` | peak speed <= `v_legal_max` when the caller supplies it | `v` (+ argument) | caller's legal cap, not certified |

Notes:

* `a_y` is the logged plant truth `v*r`; `kappa` is the road curvature, so the lane-change check
  measures the manoeuvre's excess over the curvature demand.
* The 0.5 s jerk rule is evaluated on the log grid (endpoint difference over
  `round(0.5/dt)` samples), which is the same average a compliance test would take.
* `fcw_lead_unavoidable` is an optional boolean column: a PARTIAL/FULL onset flagged `True` is
  excused from the FCW lead. The runner does **not** log that flag today, so an unavoidable
  onset in a runner log is scored like any other and may fail `aeb_fcw_lead`. The AEB output
  field carries the information (`AebOutput.fcw_lead_violated_unavoidable`); logging it is a
  runner change outside this package.
* `speed_cap` deliberately takes the cap as an argument instead of reading the logged `v_limit`:
  `v_limit` is the road/traffic-sign limit used by the speed planner, not a legal type-approval
  datum.

## Interpreting results

* `PASS`: the check was applicable and the run stayed inside the target.
* `FAIL`: the run violated the target. That is a finding about the run (or the stack), not an
  error in the checker. Checks are deliberately not relaxed to make a run pass.
* `NOT_APPLICABLE`: a needed column is absent, the log is too short, or the manoeuvre/event did
  not occur. "Not triggered" is not evidence that the behaviour would have been correct.

Observed on the current catalogue (20 Hz logs, seed 0, `RunConfig(behavior_enabled=True)` for the
lane-change case): `indicator_before_lateral_*`, `lc_duration`, `indicator_off_after_lc` and
`lat_accel` pass on `LC-overtake-straight-90`, while `lc_a_y_above_curvature` fails (measured
~1.4 m/s^2 of manoeuvre a_y above curvature against the 1.0 target) even though the planner
budgets 1.0. Treat that number as a measurement of the current trajectory tracking, not as a
validated compliance result. `AEB-lead-stopped-50` passes `aeb_fcw_lead` at exactly 0.8 s and
`aeb_decel` at ~7.9 m/s^2.
