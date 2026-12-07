DRAFT - NOT REVIEWED - NOT A SAFETY CASE - NOT EVIDENCE OF COMPLIANCE

# SOTIF triggering conditions (draft)

## 1. Status and reading guide

This draft lists functional insufficiencies and triggering conditions in the sense used by
ISO 21448, for the item defined in `ITEM_DEFINITION.md`. It is informed by ISO 21448 and is not a
compliant SOTIF analysis. It contains no field data, no scenario-completeness argument and no
residual-risk acceptance. Every mitigation below is a simulation function, so "mitigated" means
"handled inside the surrogate", never "validated".

Two terms are used strictly:

* a functional insufficiency is a limitation of the intended function or of its implementation;
* a triggering condition is a scenario or environment input that exposes the insufficiency.

The central insufficiency of this item is that perception is a surrogate sensor model on ground
truth. Lane and object measurements are truth plus Gaussian noise, with no camera, radar or
detector (`adas/sim/sensors.py:1-9`, `adas/sim/sensors.py:38-46`, `adas/sim/sensors.py:120-137`),
and the CARLA adapter states the same (`adas/carla_bridge/world.py:26-29`). Nothing below can
therefore be read as evidence about a real perception stack.

The implementation citations below were re-checked line by line against the working tree on
27 Nov 2026. The tree is being edited by other tasks, so a later tree may have moved a line
again; the named function or class is the stable anchor.

## 2. Summary

| ID | Triggering condition | Insufficiency exposed | Mitigation in code | Status |
|---|---|---|---|---|
| TC-01 | Any real-world scene | Perception has no real sensor; truth is consumed with noise | noise model, lane filter, M3, M9 | NONE for real perception |
| TC-02 | Missing or worn lane markings | Lane measurement disappears or is wrong | dropout fault, dead reckoning, lane-age monitor, MRM | PARTIAL |
| TC-03 | Curvature beyond the design range | Model and controller are outside their design point | curvature plausibility check, speed cap, envelope | PARTIAL |
| TC-04 | Cut-in by another road user | Target appears inside the corridor late; the lateral rate that predicts it is raw actor truth, not a measurement | path-relative corridor, ACC persistence filter, AEB predictive in-path, abort | PARTIAL |
| TC-05 | Stopped vehicle in path | Range and closing-speed assumptions break at standstill | required-deceleration law, HOLD, stopped-lead scenario | MITIGATED-IN-SIM |
| TC-06 | Low friction | Deceleration and steering authority are overestimated | fixed friction clamp only | NONE |
| TC-07 | Latency and jitter | Stale measurement and late actuation | fixed latency, AEB latency term, overrun monitor | PARTIAL |
| TC-08 | Localisation drift or map error | Wrong station or curvature feeds the controllers | EKF, M9, map trust gate, synthetic landmarks | PARTIAL |

## 3. TC-01 Surrogate perception

Insufficiency: the item does not perceive. `measure_lane` adds white noise to the true Frenet
errors and stamps a fixed confidence of 0.9 (`adas/sim/sensors.py:38-46`); `measure_objects` adds
noise to true station and speed differences (`adas/sim/sensors.py:120-137`). The lane confidence
is a constant, not a measure of marking quality (`adas/sim/sensors.py:29`,
`adas/sim/sensors.py:44-45`), so the confidence gates in LDW and in the supervisor
(`adas/features/ldw.py:59`, `adas/features/ldw.py:111`, `adas/supervisor/supervisor.py:20`) cannot
distinguish a clean line from a poor one. There is no occlusion, glare, rain, spray, shadow,
guardrail, road-edge or construction-zone model.

Current mitigation: a fixed-gain lane filter smooths the noise (`adas/sim/sensors.py:48-58`,
`adas/sim/sensors.py:98-103`), monitor M3 rejects non-finite, over-curved or out-of-lane estimates
against `|kappa|`, `|e_y|` and `|e_psi|` bounds (`adas/safety/monitors.py:51-56`), and M9 covers
localisation, not lane perception (`adas/safety/loc_monitor.py:140-164`). The mitigation is a
surrogate, so the row is NONE for any real deployment.

What this means for the other rows: every "mitigated" label below describes how the surrogate
handles the condition. It is not a claim that the same handling survives a real camera.

## 4. TC-02 Missing lane markings

Insufficiency: the lane tracker can only dead-reckon from the last valid estimate. Without a
measurement, `track_lane` propagates `e_y` and `e_psi` with the measured steering angle and the
last curvature (`adas/sim/sensors.py:66-73`, `adas/sim/sensors.py:88-96`) and keeps the age of the
last real measurement (`adas/sim/sensors.py:80-82`).

Current mitigation:

* the lane dropout fault exists in the scenario model (`adas/sim/scenario.py:39`) and
  `measure_lane` returns `None` while it is active (`adas/sim/sensors.py:39-40`);
* the lane-age monitor M2 raises a recoverable fault after 0.15 s
  (`adas/safety/monitors.py:93-95`), and the supervisor leaves ENGAGED (T5) or goes to MRM when
  the age exceeds the maximum (T6, `adas/supervisor/statechart.py:96-101`);
* MRM ramps to a stop while the lateral controllers keep using the dead-reckoned estimate, which
  starts from the last valid measurement (`adas/sim/sensors.py:88-94`,
  `adas/arbitration/arbiter.py:95-107`);
* closed-loop scenarios exist for a 0.5 s and a 24 s dropout
  (`adas/sim/scenario.py:257-266`).

Residual risk: dead reckoning drifts with the curvature and steering error, and the drift is not
bounded between measurements. The fallback after 1.0 s is MRM, not a lane-keeping function.

## 5. TC-03 Curvature beyond the design range

Insufficiency: the MPC preview and the speed planner assume the map curvature is correct and
moderate. The controller model is linear time varying along the previewed curvature
(`adas/control/lateral_mpc.py:115-130`), and the speed cap is `sqrt(a_y_max / |kappa|)`
(`adas/features/speed_planner.py:47-69`).

Current mitigation: monitor M3 treats `|kappa| > 0.1 1/m` as implausible and sets confidence to
zero, which forces DEGRADED (`adas/safety/monitors.py:21`, `adas/safety/monitors.py:51-56`,
`adas/safety/monitors.py:90-92`). The planned lateral acceleration is capped at 2.3 m/s2
(`adas/features/speed_planner.py:24`) and the steering envelope at 6 m/s2
(`adas/safety/envelope.py:47`). The soft lane bound is 0.6 m (`adas/control/lateral_mpc.py:46`).

Residual risk: the 0.1 1/m threshold is a stated design choice, not a demonstrated limit, and the
surrogate roads only go to R80 (`adas/sim/scenario.py:106-115`). A road sharper than R10 m makes
the lane estimate invalid rather than making the controller handle it. No scenario in the
surrogate catalogue crosses the threshold, and the CARLA campaign selects routes with curvature up
to about 0.1 1/m and excludes routes with a spike above 0.2 1/m
(`adas/carla_bridge/campaign.py:76-81`).

## 6. TC-04 Cut-ins and crossing paths

Insufficiency: an object is measured as a position, a longitudinal relative speed and a lateral
relative speed (`adas/core/types.py:97-117`). The lateral rate is now populated, but from the actor
truth, not from a measurement: `measure_objects` copies `ActorTruth.v_l` and adds noise only when
`sigma_vy > 0`, which is not the default (`adas/sim/sensors.py:35`,
`adas/sim/sensors.py:129-131`); the scripted actors' rate is a central difference of the scripted
lateral function (`adas/sim/runner.py:106-108`), and the CARLA adapter projects the actor velocity
on the path normal (`adas/carla_bridge/world.py:140-149`). A real cut-in would have to be estimated
from noisy detections; here the number is close to perfect. There is still no lateral acceleration
model for other actors and no multi-hypothesis prediction. The offset itself is path-relative
(`adas/core/types.py:99-111`), and until task Z the corridor test subtracted `0.5 * kappa *
x_rel^2` from it as well, counting the curvature twice; on a bend that term, not the measured
offset, decided the test (the false AEB and false ACC follow it produced are described in H-04 of
`HARA_DRAFT.md`).

Current mitigation:

* ACC is position-only and keeps its current target until a nearer object has been nearest for
  three ticks (`adas/features/target_selection.py:4-5`, `adas/features/target_selection.py:26`,
  `adas/features/target_selection.py:89-104`);
* AEB uses `predictive_in_path`: an object outside the corridor now is also a candidate when its
  constant-velocity prediction, over at most `t_pred_max = 3.0 s`, puts its predicted offset from
  the ego path inside the corridor widened by its width (`adas/features/target_selection.py:27-29`,
  `adas/features/target_selection.py:57-79`). The prediction is evaluated when the ego reaches the
  object and over the window in which the ego occupies its station (`ego_length = 4.7 m`), not at a
  capped time, and an object that is not closing gives the position-only answer. A vehicle lateral
  rate below 0.3 m/s is treated as zero (`adas/features/target_selection.py:50-54`).
  `_lead_of` passes `predictive=True` (`adas/sim/pipeline.py:394-400`). All of those constants are
  PROPOSED, not measured, and the prediction is linear in time and assumes the curvature stays at
  its current value along the preview;
* a lane change in progress is aborted when the target-lane gap becomes unsafe
  (`adas/planning/behavior.py:460-482`);
* one scripted cut-in exists in the surrogate catalogue, `ACC-cut-in-60`
  (`adas/sim/scenario.py:252-256`), and the CARLA campaign has crossing-VRU cases
  (`adas/carla_bridge/campaign.py:107-120`).

Residual risk: the scripted actors are not reactive (`adas/sim/scenario.py:1-6`), so the predictor
is exercised against motion it already knows. In the surrogate catalogues the predictive term can
only change a decision in three distinct scenario names (`ACC-cut-in-60`, `EVADE-obstacle-80`,
`EVADE-blocked-80`, five catalogue entries because the two EVADE cases appear in two catalogues); a
sweep of the four catalogues at seeds 0 and 1 (102 runs, 10 of them with a laterally moving actor)
found no change in AEB activation against the position-only test, which is expected rather than
reassuring because the other 92 runs have a laterally stationary actor. In CARLA the crossing-VRU
cases are the only runs that exercise the term against a moving object, and the record there is: 4
of 6 cases collided with the position-only test, 0 of 6 with the predictive term (one of them a
0.00 m near-miss), and 2 of 6 after the frame fix that removed the double-counted curvature offset
from the term's input (`campaign_vru_20261127-001055`, `campaign_vru_predict_20261127-004515`,
`campaign_full_Z_20261127-022421`, `campaign_vru_vis_20261127-034948`). Both remaining collisions
are cyclists whose crossing starts about 0.78 s before the ego arrives. AEB brakes within one tick
(Z run) or two ticks (vis run) of the crossing start, with no FCW and the unavoidable flag set, so
the reaction is not late in ticks: the object enters the prediction too late to stop from 8.4-9.2
m/s. The visible-crossing cyclist geometry, where the VRU moves 4 s before the ego arrives, could
not be spawned on Town10HD_Opt at `l0 = 16.7 m`, so the one geometry that would give the predictor
a longer look has no data. A real cut-in that changes its lateral speed inside the horizon is
outside the model. Metrics still treat a large gap derivative as a target switch, not as closing
(`adas/sim/metrics.py:71`).

## 7. TC-05 Stopped vehicles

Insufficiency: a stationary lead removes the time-gap term and makes the required deceleration a
pure distance problem. The stopping distance also depends on the friction the item assumes.

Current mitigation: `required_deceleration` handles a stopped or braking lead, the latency term
and the standstill margin, and returns infinity when the gap cannot recover
(`adas/features/aeb.py:96-126`). AEB latches and, once stopped, holds the brake until the lead
moves away or the driver overrides (`adas/features/aeb.py:148-149`,
`adas/features/aeb.py:187-199`). Closed-loop scenarios cover a stopped lead at 50 km/h and a
braking lead at 60 km/h (`adas/sim/scenario.py:238-245`), with unit and harness tests in
`adas/tests/test_aeb.py`.

Residual risk: the target must be inside the forward sensor range of 150 m
(`adas/sim/sensors.py:33`) and inside a corridor whose default width is 2.6 m
(`adas/features/target_selection.py:24`), widened by the object width but not by any uncertainty.
A narrow obstacle, a pedestrian or a vehicle offset within the lane can fall outside that corridor.
The surrogate catalogue has no pedestrian scenario, although the target selector accepts the kind
(`adas/features/target_selection.py:19`); the CARLA campaign does have crossing pedestrian and
cyclist cases, and a cyclist arrives there as `ObjectKind.VEHICLE`
(`adas/carla_bridge/world.py:17-19`).

## 8. TC-06 Low friction

Insufficiency: friction is a constant 0.9 in the vehicle parameters (`adas/core/types.py:25`). It
is used as the physical braking clamp (`adas/safety/envelope.py:101-102`) and as the plant's braking
limit, and the AEB configuration notes that the plant clamps at `-mu g`
(`adas/features/aeb.py:54`). There is no friction estimate, no wet or icy surface model, and no
scenario field for surface state (`adas/sim/scenario.py:72-94`).

Current mitigation: NONE. The item assumes a high-friction surface. The only related behaviour is
that the AEB full-braking demand of -8 m/s2 sits inside the physical clamp of -mu g at mu = 0.9
(`adas/features/aeb.py:54`, `adas/safety/envelope.py:101-102`). That clamp is correct for the assumed
friction and does nothing when the assumption is wrong, because mu is never estimated or lowered.
Steering authority is likewise derived from the same constant.

Measured performance limitation, related but not the same thing: in the CARLA crossing-VRU runs the
peak deceleration measured in the two colliding runs was 6.52 and 6.61 m/s^2 while AEB commanded
FULL at -8 m/s^2 (`adas/features/aeb.py:54`; the `a_ref` column of
`campaign_vru_vis_20261127-034948/summary.csv`), because the accel-to-pedal map is PROPOSED
(`adas/carla_bridge/bridge.py:63-70`). The deceleration the AEB law assumes is therefore larger
than the vehicle delivers, and the deficit matters exactly where the margin is small: those two
cases would have been avoidable at the measured deceleration with 0.81 m and 0.31 m to spare, and
not at all once the 0.10 s from crossing start to FULL is added (H-05 in `HARA_DRAFT.md`). This is
[SIM-CARLA, not validated] and the runs are not bit-reproducible (the two impact speeds were
2.01 m/s and 3.69 m/s in one run and 3.58 m/s and 4.31 m/s in the other).

This is the highest-severity open item in this list because both braking distance and lateral
authority scale with friction, and neither is monitored.

## 9. TC-07 Latency and jitter

Insufficiency: the stack assumes a fixed 0.05 s tick (`adas/sim/pipeline.py:105`). Lane
measurements carry a 0.05 s stamp delay (`adas/sim/sensors.py:28`, `adas/sim/sensors.py:46`) and
are propagated over that delay (`adas/sim/sensors.py:96-97`). Object measurements carry no delay
and are stamped at capture (`adas/sim/sensors.py:136`). AEB includes a 0.3 s sensing and actuation
latency in its required-deceleration law (`adas/features/aeb.py:46`, `adas/features/aeb.py:109`).

Current mitigation: the delayed lane update is unit-tested in the EKF
(`adas/tests/test_frenet_ekf.py`, `test_delayed_lane_measurement_matches_on_time_epoch`), and
monitor M5 counts overruns (`adas/safety/monitors.py:100-104`). The frame-stall watchdog reacts
after 0.15 s (`adas/safety/monitors.py:25`, `adas/safety/monitors.py:115-122`).

Residual risk: the overrun monitor is inert in the closed loop because the stack is given
`compute_time = 0` for determinism (`adas/sim/pipeline.py:42`, `adas/sim/pipeline.py:546`).
No jitter, dropped frame, scheduling delay or clock skew is modelled, and the object path has no
latency at all.

## 10. TC-08 Localisation drift and map error

Insufficiency: in `loc_mode="est"` the controllers use the station and curvature of a prior map at
the EKF estimate, not the true station (`adas/sim/pipeline.py:450-478`). A drifting filter or a
wrong prior therefore shifts every map consumer.

Current mitigation: the Frenet EKF fuses odometry, lane measurements and synthetic landmark
range-bearing observations (`adas/localization/frenet_ekf.py:345`); M9 runs a windowed NIS test,
covariance and update-age checks, a curvature mismatch test and a landmark rejection ratio
(`adas/safety/loc_monitor.py:1-28`, `adas/safety/loc_monitor.py:140-164`); when M9 degrades, the
map consumers switch to a constant-curvature map built from the lane curvature
(`adas/sim/pipeline.py:472-473`); injected map offsets, curvature scaling and landmark blackouts
are exercised in the localisation catalogue (`adas/sim/scenario.py:43-47`,
`adas/sim/scenario.py:381-406`).

Residual risk: ground-truth mode bypasses the whole question (`adas/sim/pipeline.py:426-427`),
the landmarks are synthetic poles every 25 m generated by the adapter
(`adas/carla_bridge/world.py:23-24`), and the thresholds in M9 are explicitly design choices, not
measurements (`adas/safety/loc_monitor.py:11`). The M9 detection latency is 0.5 s at the
configured k-of-n, i.e. `(nis_k - 1) dt` (`adas/safety/loc_monitor.py:43-45`).

## 11. Other insufficiencies found in the code

* Object lateral position uses a straight-road station difference, which is biased on curves
  (`adas/sim/sensors.py:6-8`); the lateral rate added to a track is the actor truth, not a
  measurement (`adas/sim/sensors.py:117`, `adas/sim/sensors.py:129-131`).
* The path-relative offset is a surrogate convention. `ObjectTrack.y_rel` and `v_rel_y` are defined
  with respect to the ego path (`adas/core/types.py:99-111`), which the surrogate fills from truth
  and the CARLA adapter from a path projection (`adas/carla_bridge/world.py:140-149`); a real
  detector reports range and bearing in the vehicle frame, and the transform to the path frame does
  not exist. Until task Z the corridor test also subtracted `0.5 * kappa * x_rel^2` from that
  offset, which counted the curvature twice; the false AEB it produced on Town10HD_Opt (`npc5` and
  `lead_brake`) and the false ACC follow in the EVADE scenarios are described in H-04.
* Actors are scripted, so no other road user reacts to the ego (`adas/sim/runner.py:12`).
* The lane confidence is constant, so neither c_min nor c_engage tests marking quality
  (`adas/sim/sensors.py:29`, `adas/features/ldw.py:59`, `adas/supervisor/supervisor.py:20`).
* The behaviour planner is off in the default configuration (`adas/sim/pipeline.py:128`), so the
  default scenario catalogue draws no plan. A behaviour-enabled catalogue exists
  (`adas/sim/scenario.py:176-225`) and is exercised by `adas/tests/test_planning_integration.py`,
  not by the pinned surrogate campaign. The stack passes the lane curvature but not the
  solid-line flags the planner accepts, so a solid-line trigger cannot be exercised
  (`adas/sim/pipeline.py:315-326`, `adas/planning/behavior.py:150-151`).
* The driver state is a scripted `DriverSignals` sample, not a measurement
  (`adas/hmi/driver_state.py:12-18`). With `hmi_enabled` the tick escalates it to warning levels,
  an RMF request or a hand-back, but the default configuration runs no driver monitoring and no
  real sensor exists (see H-08 in `HARA_DRAFT.md`).
* TSR consumes oracle sign tracks (`adas/features/tsr.py:1-8`) and the CARLA bridge supplies no
  signs (`adas/carla_bridge/world.py:22`).
* The AEB crossing prediction is constant-velocity over a 3.0 s horizon drawn from the actor's
  true lateral rate, so it is only as good as an unmeasured input and it has no uncertainty
  bound (TC-04).

## 12. What would be needed before this list means anything

Scenario coverage per condition, a real or replayed sensor stream, a friction estimate or a
declared friction envelope, measured latency distributions, a driver-state sensor, a
crossing-cyclist case that is passed rather than collided, a visible-crossing cyclist geometry that
can be spawned, and a statistical argument for the acceptance of the residual risk. None of these
exist in the repository today.
