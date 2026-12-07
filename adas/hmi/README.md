# `adas/hmi` - driver monitoring, HMI escalation and steering-torque override

**[SIM-SURROGATE]** Every signal and constant here is a simulation assumption. This package is
not a driver-monitoring implementation, has not been validated against a camera or a torque
sensor, and makes **no compliance claim** for UN R171, UN R79 or any other regulation. It exists
so the stack can react to hands-off / eyes-off / override events in closed-loop surrogate runs.

## Modules

| Module | Purpose |
|---|---|
| `driver_state.py` | `DriverSignals` (hands-on, eyes-on-road, wheel torque, responsive) and `DriverScript`: timed events evaluated by `signals_at(script, t)`. Stand-in for a real DMS camera + hands-on sensor. |
| `escalation.py` | `escalation_step(signals, system_engaged, memory, cfg, dt) -> (HmiOutput, HmiMemory)`. Warning ladder `NONE -> VISUAL -> ACOUSTIC -> RMF_REQUEST`, plus `request_disengage` for the R79 profile. |
| `cluster.py` | What the driver sees and hears: `cluster_view(row)` (one banner, ADB/ACC/limit lamps) drawn by `viz/overlay.py`, and `write_wav` (the warning sounds of a logged run). English text only; no live sound. |
| `steering_torque.py` | `steering_torque(delta_driver, delta_cmd, cfg)` estimates wheel torque from the angle mismatch; `override_detect(torque, engaged, memory, cfg, dt)` debounces it. |

All functions are pure: inputs and memory are frozen and never mutated; the new memory is
returned.

## Escalation profiles (`HmiConfig.profile`)

Timings are the values the task that created this package read from the cited documents. Where
the read text did not fix a value it is marked **UNVERIFIED / PROPOSED**; treat every number as a
surrogate design choice.

### `"R171"` - UN R171 00 series, as read

| Condition | Visual | Acoustic | Final |
|---|---|---|---|
| hands off | 5 s | 15 s (5 + 10) | RMF request |
| eyes off road | 5 s | 8 s (5 + 3) | RMF request |

- RMF request = `request_rmf=True`, `hazard_lights=True`; the deceleration floor is
  `HmiConfig.rmf_decel = -4.0` m/s^2 and the MRM ramp is asserted to stay at or above it.
- The delay from the acoustic warning to the RMF request is **UNVERIFIED** (default 10 s,
  `r171_t_rmf_after_acoustic`); the read text does not fix it.
- A driver sampled as `responsive=False` skips the remaining acoustic period: the RMF threshold
  collapses to the acoustic threshold. This shortcut is **PROPOSED**, not text.
- When both conditions are active, the higher level wins; on a tie hands-off wins.

### `"R79_B1"` - UN R79 rev4 5.6.2.2.5, as read

| Hands off | Level | Action |
|---|---|---|
| 15 s | `VISUAL` | optical warning |
| 30 s | `ACOUSTIC` | acoustic warning |
| 60 s | `ACOUSTIC` | `request_disengage=True` (30 s after the acoustic warning starts) |

Acting exactly at the 30 s deadline is **PROPOSED** - the text says "within 30 s". The R79
profile supervises hands only; eyes-off and `responsive` are ignored (their timers are still
reported). It never requests RMF and never lights the hazard lights.

## Timing semantics

- Timers run only while `system_engaged` is true; otherwise memory resets to zero and every
  request is false.
- Each condition has its own timer. When the condition clears, its timer restarts at zero and
  the level drops to `NONE` immediately (no debounce, no latch). A real system may hold warnings
  for a minimum time; that is not modelled, and the scripted input makes chatter the scenario's
  responsibility.
- Thresholds are `>=` crossings at tick resolution (dt is supplied by the caller).

## Steering torque and override

- `torque = K_drv * (delta_driver - delta_cmd) * steering_ratio`, saturated to
  `+/- torque_max`; positive means the driver asks for more right angle than the command.
  `K_drv`, `steering_ratio`, `torque_max` are **PROPOSED**.
- `override_detect` sets `override=True` after `|torque| >= T_override` for `t_ovr` while
  engaged; it clears as soon as the torque drops below the threshold.
- UN R79, as read, bounds the override force at the steering control to 50 N. With
  `wheel_radius = 0.19 m` (**PROPOSED**) that is 9.5 Nm, so `T_override` (default 3 Nm,
  **PROPOSED**) is well inside the bound. The test asserts `T_override < 9.5 Nm`.

## Not done here

Integration into `adas/sim/pipeline.py`, the supervisor statechart (RMF/disengage guards) and the
arbiter is intentionally left to the integration change: this package is standalone and does not
import the stack. RMF feasibility (e.g. deceleration build-up, hazard-light actuation) is not
modelled beyond the request flags.
