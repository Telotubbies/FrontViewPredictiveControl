DRAFT - NOT REVIEWED - NOT A SAFETY CASE - NOT EVIDENCE OF COMPLIANCE

# Hazard analysis and risk assessment (draft)

## 1. Status and method

This is an engineer's draft prepared for discussion. It is informed by the HARA concepts of
ISO 26262-3 and ISO 26262-9 but it is not a compliant HARA, no ASIL has been assigned to the item,
and no confirmation measure has been performed. Every severity, exposure, controllability and
ASIL value below is a proposal that a review has to accept, change or reject.

The analysis covers the item defined in `ITEM_DEFINITION.md`: the `adas/` stack in its simulated
environment. The item has no field exposure. Exposure ratings therefore describe the intended
use (a Level 2 system on a highway or arterial road), not measured or published accident data.
Severity ratings describe the physical consequence if the malfunction occurs in that use.
Controllability ratings assume an attentive driver who supervises the system, as stated in the
item assumptions (`adas/core/types.py:121-129`), and they assume that no driver state is measured:
the optional `adas/hmi` ladder runs on scripted signals when `hmi_enabled` is set, and the default
configuration runs no driver monitoring.

The scales used, shortened:

| Class | Severity | Exposure | Controllability |
|---|---|---|---|
| S0 / E0 / C0 | no injuries | incredible | controllable in general |
| S1 / E1 / C1 | light to moderate injuries | very low probability | simply controllable |
| S2 / E2 / C2 | severe and life-threatening injuries possible | low probability | normally controllable |
| S3 / E3 / C3 | life-threatening to fatal injuries likely | medium probability | difficult to control or uncontrollable |

Reference: NHTSA report DOT HS 812 572 is a relevant public reference on lane-centering functional
safety and on the hazard space of lateral control. It is named here as reading material only. No
number, finding or conclusion from that report is used or quoted in this draft.

The implementation citations below were re-checked line by line against the working tree on
27 Nov 2026. The tree is being edited by other tasks, so a later tree may have moved a line
again; the named function or class is the stable anchor.

## 2. Hazardous events

| ID | Malfunction | Hazardous event | Situation | S | E | C | Proposed ASIL |
|---|---|---|---|---|---|---|---|
| H-01 | Unintended steering | Lateral command not matching driver intent or road geometry; vehicle leaves the lane or departs the road | ENGAGED, 60 to 90 km/h, straight or curved road | S3 | E4 | C3 | D |
| H-02 | Missing steering | Needed lateral correction is not applied; vehicle drifts out of the lane | ENGAGED, curve or offset, 60 to 90 km/h | S3 | E3 | C2 | B |
| H-03 | Excessive steering | Correction is larger or faster than needed; overshoot across the lane or into the adjacent lane | ENGAGED, lane departure correction, 60 to 90 km/h | S3 | E4 | C2 | C |
| H-04 | Unintended braking | Braking without a real threat, up to the AEB demand, including at standstill hold | ENGAGED or STANDBY, 50 to 90 km/h, following traffic | S3 | E3 | C2 | B |
| H-05 | Missing braking | No braking, or braking below the required deceleration, for a real obstacle | ENGAGED, stationary or decelerating lead, 30 to 90 km/h | S3 | E4 | C3 | D |
| H-06 | Unintended lane change into an occupied lane | Manoeuvre starts or continues although the target lane is occupied | ENGAGED with the planner enabled, 60 to 90 km/h | S3 | E3 | C2 | B |
| H-07 | Failure to warn the driver | LDW, FCW or degradation warning is not produced when the condition exists | Any driving state where the driver relies on the warning | S2 | E4 | C2 | B |
| H-08 | Driver not monitored | System does not detect that the driver is unavailable and continues lateral and longitudinal control | ENGAGED, driver incapacitated, any speed | S3 | E3 | C3 | C |

The proposals are not independent of each other. H-01 and H-03 are candidates for merging into one
"incorrect lateral command" event in review, and H-04 and H-05 are the two directions of one
longitudinal malfunction. They are kept separate here because the code mitigates them with
different mechanisms.

## 3. Rationale per event

### H-01 Unintended steering (proposed ASIL D)

The MPC is free to demand any steering angle inside its own constraints
(`adas/control/lateral_mpc.py:240`, `adas/control/lateral_mpc.py:148-192`). The envelope then caps
the applied magnitude at a speed-dependent limit that corresponds to 6 m/s2 lateral acceleration
(`adas/safety/envelope.py:41-49`, `adas/safety/envelope.py:52-56`), bounds the mean lateral jerk
over a 0.5 s window in the comfort layer (`adas/safety/envelope.py:78-92`), and the arbiter
rate-limits each change from the previous command (`adas/arbitration/arbiter.py:141`). A sustained
6 m/s2 lateral demand at 90 km/h is a large disturbance, and the default configuration has no
hands-on detection and no output that warns the driver the system is about to steer. There is no
independent plausibility check of the
final command against the road other than monitor M7, which only checks physical limits
(`adas/safety/monitors.py:59-67`). Proposal: S3, E4, C3, ASIL D.

### H-02 Missing steering (proposed ASIL B)

A solver failure does not raise: the MPC returns `ok=False` and holds the last command
(`adas/control/lateral_mpc.py:265-268`). The arbiter then falls back to LQR, then pure pursuit, in
ENGAGED (`adas/arbitration/arbiter.py:33-37`). One solver failure moves the supervisor to
DEGRADED and repeated failures to MRM (`adas/supervisor/supervisor.py:81-88`,
`adas/supervisor/statechart.py:101-104`). Missing steering is therefore covered by degraded-mode
fallbacks and by the driver being able to steer, which supports C2. Proposal: S3, E3, C2, ASIL B.

### H-03 Excessive steering (proposed ASIL C)

The correction is generated by the MPC and bounded by the envelope and the rate limit cited above.
Two mitigations reduce severity and controllability relative to H-01: the correction follows a
real departure, so the driver has a cue, and it is rate-limited from the previous angle
(`adas/arbitration/arbiter.py:141`). What is missing is a quantitative limit on the correction
relative to the measured departure. The lateral-jerk checks pass in this tree
(`adas/tests/test_features_regulatory.py`, 20 tests including the 0.5 s mean-jerk cases) but they
check the surrogate plant against a design target read from UN R79 / UN R171, not the real
vehicle, so the comfort claim is demonstrated in simulation only.
Proposal: S3, E4, C2, ASIL C.

### H-04 Unintended braking (proposed ASIL B)

AEB is an upper-level braking source that the arbiter takes by minimum, and it is never raised by
another function (`adas/arbitration/arbiter.py:3-8`, `adas/arbitration/arbiter.py:116-117`). AEB
bypasses the comfort jerk limit but remains inside the friction clamp
(`adas/safety/envelope.py:5-6`, `adas/safety/envelope.py:101-102`). There is a unit test that no
target never brakes (`adas/tests/test_aeb.py`, `test_no_target_never_brakes`), but no closed-loop
false-positive test, no plausibility cross-check against a second sensor, and no driver monitoring
to shorten exposure. The AEB target test carries a predictive term, so an object that is outside
the corridor now can become a temporary target when it is predicted to be inside it
(`adas/features/target_selection.py:57-79`); the horizon, the deadband and the corridor width are
PROPOSED. A sweep of the four surrogate catalogues at seeds 0 and 1 (102 runs, 10 of which - five
scenario entries across the catalogues - contain a laterally moving scripted actor) showed no
change in AEB activation against the position-only test, but that sweep is weak evidence: only
those 10 runs exercise the term at all, and every other run has a laterally stationary actor.

History of a false positive, stated plainly. Until task Z the corridor test subtracted
`0.5 * kappa * x_rel^2` from `y_rel` although `y_rel` is already path-relative
(`adas/core/types.py:99-106`): the curvature was counted twice. The subtracted term grows with the
square of range, so on a bend it could dominate the corridor half-width of about 2.2 m - at
`kappa = 0.05 1/m` it reaches 2.2 m at 9.4 m of range and 39 m at 40 m, i.e. more than a lane. The
term is gone and the test is now position-only in the path frame
(`adas/features/target_selection.py:43-47`). Two measured consequences. In the 26 Nov 2026 CARLA
campaign the Town10HD_Opt `npc5` and `lead_brake` runs drove AEB to PARTIAL/FULL; in the campaign
after the fix both log AEB OFF on every tick (`campaign_full_20261126-234808` before,
`campaign_full_Z_20261127-022421` after). Other modules changed between those two campaigns, so
that is an observation and not a controlled experiment. A rerun of the four surrogate catalogues at
seed 0 (51 runs) with the old and the new corridor gives the same AEB level set and the same
collision outcome in every scenario, so the surrogate campaign does not see the defect at all; the
only check on it today is the unit test that pins the path-relative frame, which was added with the
fix (`adas/tests/test_crossing_aeb.py`,
`test_corridor_is_path_relative_so_a_same_lane_object_on_a_curve_is_in_path`). In the
`EVADE-obstacle-80` and `EVADE-blocked-80` scenarios ACC entered FOLLOW at 5.6 s and 5.1 s while
the ego was still far behind an object 3.5 m off its path - the obstacle before it changed lane in
the first case, the two blockers in the second - and it now stays in CRUISE until the obstacle
changes lane at 10.0 s (`adas/sim/scenario.py:215-224`). In those two runs the lane estimate read
`kappa` between 1.4e-4 and 2.0e-4 1/m on a straight road, which at 137 m to 145 m of range still
moves the offset by 1.4 m to 2.1 m - enough, against a 2.2 m corridor half-width, to admit an
object in the next lane. The CARLA campaign and that manual before/after run found what the suite
missed.
Proposal: S3, E3, C2, ASIL B.

### H-05 Missing braking (proposed ASIL D)

Required deceleration is computed from gap, speeds, lead acceleration, system latency and a
standstill margin (`adas/features/aeb.py:96-126`), then staged FCW, PARTIAL, FULL or HOLD
(`adas/features/aeb.py:129-136`). Braking is held at FCW for at least the configured 0.8 s warning
lead unless the required deceleration already exceeds the full-braking authority
(`adas/features/aeb.py:60`, `adas/features/aeb.py:153-163`). Braking latches and escalates only;
release needs a clear threat for one second (`adas/features/aeb.py:166-184`,
`adas/features/aeb.py:187-199`). The chain is tested in longitudinal harness runs
(`adas/tests/test_aeb.py`, `test_stationary_lead_no_collision_ccrs` and related). The residual
failure path is perception: the gap comes from the surrogate sensor model, the AEB in-path test is
a corridor widened by the object width plus a constant-velocity lateral prediction, used only when
the ego reaches the object within 3.0 s of prediction
(`adas/features/target_selection.py:24`, `adas/features/target_selection.py:57-79`), and
there is no independent braking path. A missed stop at speed is likely fatal. A forward collision
warning is designed to precede braking by 0.8 s, but it is only a flag with no HMI actuator in this
item (H-07), so it does not reach the driver.

Measured in CARLA [SIM-CARLA, not validated], crossing-VRU cases only, in the order they were run.
With the position-only test 4 of 6 cases collided, one pedestrian at 40 km/h and three cyclists
(`campaign_vru_20261127-001055/summary.md`). With the predictive term 0 of 6 collided, but one was
a 0.00 m near-miss (`campaign_vru_predict_20261127-004515/summary.md`); those runs fed the test an
offset that still contained the double-counted curvature term (H-04), so their 0.00 m, 0.27 m and
0.42 m gaps are not a result of the current target test. After the frame fix of task Z two of the
six collide, both cyclists in the sudden-emergence geometry
(`campaign_full_Z_20261127-022421/summary.md`, `campaign_vru_vis_20261127-034948/summary.md`). The
pedestrian cases are avoided, with a minimum truth gap of 2.74 m / 2.94 m / 5.18 m in the
sudden-emergence set and 2.74 m / 4.28 m / 3.11 m in the visible-crossing set. In the cyclist cases
the VRU starts moving only about 0.78 s before the ego arrives, because the setback is
`l0 = 3.25 m` at 15 km/h (`adas/carla_bridge/world.py:240-244`), and the first AEB output is
already FULL (0.05 s after the crossing starts in the Z run, 0.10 s in the vis run) with
`fcw_lead_violated_unavoidable` set and no FCW or PARTIAL before it (`adas/features/aeb.py:177`).
By then the required deceleration from AEB's own law, which carries a 0.3 s latency term, already
exceeded the -8 m/s^2 it can command, so the unavoidable exception fires and the 0.8 s FCW lead is
skipped by design.

The same runs bound the timing. At the crossing start the brake-only, zero-latency bound leaves a
margin of 0.81 m and 0.31 m: `v0` = 8.37 m/s and 9.24 m/s, `d_avail` = 6.18 m and 6.76 m, against
`v0^2 / (2 a_ref)` = 5.37 m and 6.45 m at the peak deceleration measured in the same run (6.52 and
6.61 m/s^2). Adding the measured 0.10 s from crossing start to FULL, the distance needed is
`v0 * 0.10 + v0^2 / (2 a_ref)` = 6.21 m and 7.38 m, which no longer fits. The bound uses
the measured deceleration, which is well below the demand: at the commanded -8 m/s^2 the
zero-latency bound would have left 1.80 m and 1.43 m. So this is not a geometry failure alone; the
response arrives too late and too weakly. The plant delivered about -6.5 m/s^2 against the
-8 m/s^2 demand (`adas/features/aeb.py:54`), so the deceleration the law assumes is not reached
through the PROPOSED accel-to-pedal map (`adas/carla_bridge/bridge.py:63-70`). The ego is still
accelerating when the crossing starts: 8.37 m/s in the 40 km/h cell and 9.24 m/s in the 60 km/h
cell, against setpoints of 11.1 and 16.7 m/s, so the cell label overstates the encounter speed.
Runs are not bit-reproducible - the impact speeds of the two collisions were 2.01 m/s and 3.69 m/s
in the Z run and 3.58 m/s and 4.31 m/s in the vis run. The visible-crossing cyclist cases could not
be spawned at `l0 = 16.7 m` on Town10HD_Opt, so that geometry has no data at all. Perception in
every one of these runs is still the surrogate model fed by CARLA truth, so none of this is
evidence about a real sensor.

Proposal: S3, E4, C3, ASIL D.

### H-06 Unintended lane change into an occupied lane (proposed ASIL B)

This event exists only when the behaviour planner is enabled; it is OFF by default
(`adas/sim/pipeline.py:128`, `adas/sim/pipeline.py:318`). Before a manoeuvre the planner checks
the nearest front and rear object in the target lane against an RSS-style distance, a critical
rear distance aligned with UN R79 Category C and a minimum TTC. For a system-initiated change it
also requires the rear sensing range. It refuses the lane when an object overlaps the ego
longitudinally
(`adas/planning/behavior.py:21-37`, `adas/planning/behavior.py:196-286`). A change in progress is
aborted when the gap becomes unsafe or permission is lost
(`adas/planning/behavior.py:460-482`). A driver request does not bypass the gap check
(`adas/planning/behavior.py:359-377`, `adas/planning/behavior.py:421-423`). Gaps are computed on
measured objects, so a missed detection becomes a missed inhibit. A BSW inhibit exists in
`adas/features/bsw.py:54-56` but is not connected to the planner, and the planner does not use it.
Proposal: S3, E3, C2, ASIL B.

### H-07 Failure to warn the driver (proposed ASIL B)

LDW produces a state and a side only; the stack logs it and no display or actuator consumes it
(`adas/features/ldw.py:109-131`, `adas/sim/pipeline.py:220-245`). AEB produces an FCW flag
(`adas/features/aeb.py:70-77`, `adas/features/aeb.py:182-183`). Both are outputs of the item, not
warnings to a human. The `adas/hmi` escalation module computes warning levels, and the stack
passes and logs them when `hmi_enabled` is set, on scripted driver signals; there is no visual,
audible or haptic actuator in the package, so no warning physically reaches the driver.
The severity is capped at S2 because an attentive Level 2 driver may still see the departure.
Proposal: S2, E4, C2, ASIL B.

### H-08 Driver not monitored (proposed ASIL C)

The item has no real driver monitoring. With `hmi_enabled` (default False) the tick runs the
`adas/hmi` escalation ladder on a scripted `DriverSignals` sample and can request an RMF or a
hand-back (`adas/hmi/driver_state.py:12-18`, `adas/hmi/escalation.py:121`,
`adas/tests/test_hmi.py`, `adas/tests/test_regulatory_integration.py`), but the signals are not
measured: there is no camera or hands-on sensor, and `DriverInput` has no hands-on, gaze,
attention or readiness field (`adas/core/types.py:121-129`). The item therefore cannot detect a
real driver becoming unavailable. The supervisor treats `takeover` as a single boolean and,
without it, continues to MRM and SAFE_STOP after a fault (`adas/supervisor/statechart.py:105-106`,
`adas/arbitration/arbiter.py:95-107`). Those states still require a driver to take over at the
end. Exposure is medium because long supervised drives include fatigue and distraction, but the
item provides no way to shorten that exposure. Proposal: S3, E3, C3, ASIL C. If the final
architecture claims Level 2 with a hands-off capability, this rating has to be revisited.

## 4. Proposed safety goals

| Goal | Text (proposed) | Events | ASIL |
|---|---|---|---|
| SG-01 | The item shall not apply lateral control that the driver cannot safely counter. | H-01, H-03 | D |
| SG-02 | The item shall detect loss of lateral control capability and reach a defined degraded or minimal-risk state. | H-02 | B |
| SG-03 | The item shall not brake without a threat that satisfies the AEB entry conditions. | H-04 | B |
| SG-04 | The item shall command at least the deceleration needed to avoid collision with a detected in-path obstacle, within the friction limit. | H-05 | D |
| SG-05 | The item shall not change lane into an occupied lane. | H-06 | B |
| SG-06 | The item shall make a pending warning or degradation state available to the driver interface. | H-07 | B |
| SG-07 | The item shall detect driver unavailability, or shall be restricted to a use case in which that detection is not needed. | H-08 | C |

SG-01 is proposed at ASIL D while the current item has a single lateral command path, no
redundancy and no independent command plausibility check. That mismatch is the main topic this
draft puts to review.

## 5. Limits of this HARA

* No field data, no accident statistics and no customer usage data were used.
* The item is simulation-only, so exposure is a judgement about intended use, not a measurement.
* The analysis assumes the driver is present and attentive. H-08 states what happens when that
  assumption fails, but no quantitative controllability study supports the C value.
* ASIL decomposition, dependent failure analysis and freedom-from-interference analysis have not
  been performed.
* No safety mechanism has been validated to the proposed integrity. The mitigations cited in
  section 3 are simulation functions, not safety mechanisms with a diagnosed fault coverage.
* No measured performance figure supports the braking authority the AEB law assumes: the peak
  deceleration measured in the two colliding CARLA runs was 6.52 and 6.61 m/s^2 against the
  -8 m/s^2 demand (`campaign_vru_vis_20261127-034948/summary.csv`), and the accel-to-pedal map is
  PROPOSED (H-05).
* The crossing-VRU evidence is incomplete and not favourable: two of the six cases collide, the
  visible-crossing cyclist set produced no data because the spawn point is off the carriageway, and
  the ego is still accelerating when the crossing starts (H-05). No surrogate-catalogue scenario
  contains a crossing road user, so this behaviour is exercised only in CARLA.
* CARLA runs are not bit-reproducible: the same two collision cases impacted at 2.01 and 3.69 m/s
  in one run and 3.58 and 4.31 m/s in another, so a single campaign row is an observation, not a
  repeatable measurement.
* The behaviour planner is off by default, so H-06 is a hazard of a function that is not yet in
  the default configuration. Its rating should be reviewed when the planner is enabled by default.

## 6. Hazards added by the AI perception and planning features (4 Dec 2026)

These hazards arrive with the opt-in roadmap features (pretrained detector, monocular depth, lattice planner,
perception health). They are proposals for review like section 2. The S, E and C classes are proposed and
no ASIL is assigned. The measured numbers come from the report files named in the last column. All the
features are opt-in and off by default, so none of these hazards exists in the default configuration.

| ID | Malfunction | Hazardous event | Proposed S / E / C | Safety mechanism | Evidence |
|---|---|---|---|---|---|
| H-09 | AI misdetection (missed or false object, class outside the COCO set) | A real obstacle is not detected, or a ghost object triggers braking or a swerve | S3 / E3 / C2 | The RSS shield and AEB act on tracks and truth-independent limits (`adas/safety/shield.py`, `adas/features/aeb.py`); the occupancy grid and ground-plane obstacles catch unnamed objects (`adas/perception/occupancy.py`, `adas/perception/ground.py`) | recall 0.667 (96/144 within 40 m) vs exit >= 0.8, MISS (`pacc-report.md`, 421 frames); live shadow score in `progress.md` (precision 1.0, recall 0.25 on 500 frames, before the roadmap) |
| H-10 | Depth mis-scale | Monocular depth is off in scale, so an object is placed too far and braking starts too late | S3 / E3 / C2 | Per-frame least-squares scale fit to flat-ground range (`fit_depth_scale`); `PH:depth` monitor in `adas/safety/perception_health.py`; RSS shield on the final command | AbsRel 0.2126 vs exit <= 0.15, MISS, oracle-segmentation assisted (`pacc-report.md`); depth fault injected: safe stop 3/3, MRM at 3.00 s (`p6fix-report.md`) |
| H-11 | Lattice infeasible | No candidate is feasible, so the planner returns no trajectory or a stop that the vehicle cannot reach | S3 / E2 / C2 | `adas/planning/lattice.py` reports the reason and the stack falls back to the legacy behaviour (`w3-sim-report.md`); the AEB and shield stay independent of the lattice | `w2-motion-report.md`: infeasible QP returns x=None with a reason; stopped-lead case ends with 4.5 m gap and no collision (`w3-sim-report.md`) |
| H-12 | Perception-health false positive | A healthy camera is judged faulty and the statechart takes ENGAGED to DEGRADED or MRM, giving an unwanted stop | S2 / E3 / C2 | Debounce and hysteresis with a latched recovery after healthy ticks (`adas/safety/perception_health.py`); statechart transitions T6 and T9 to MRM, T15 back to STANDBY on takeover (`adas/supervisor/statechart.py`) | nominal run stays OK for 1000 ticks (`adas/tests/test_perception_health.py::test_nominal_stays_ok_1000_ticks`); thresholds untuned, field rate not measured; in the s = 712 m spot run `--perception-health` stopped the car at 29 m on `PH:lane_conf` (`m7-report.md`), and SAFE_STOP on lane confidence was 22 to 24 % of leaderboard ticks (`p47-report.md`), so false-stop is observed in sim |
| H-13 | Perception-health false negative | A real camera fault (dark, blocked, frozen, slow) is not flagged, so the stack drives on bad data | S3 / E3 / C2 | The same monitor and statechart, plus the independent shield | `p6fix-report.md` section 5: camera_drop, camera_dark, lane_conf, depth and latency_2x_budget faults end in a safe stop 3/3 (MRM at 0.10, 3.00, 0.95, 3.00 and 3.05 s); latency_2x_nominal (inside the budget) continues safely 3/3 |
| H-14 | Light colour plausibility: false green longer than the filter | A RED light is seen GREEN for longer than n_green (3.0 s), the plausibility filter accepts it and the ego runs the red | S3 / E2 / C3 | `adas/safety/light_plausibility.py` holds a changed colour for n_green = 60 frames (3.0 s) before believing a change to GREEN; the 2.5 s injected glitch is stopped 3/3. n_green is NOT tuned to the fault length. | `finalfix-report.md` (sim, straight road, 50 km/h, line 70 m ahead): 0.8 s false green: no red run with or without the filter; 2.5 s: red run without the filter, stop at the line with it; 5 s: red run with and without the filter, MISS. A persistently wrong colour cannot be detected with one camera (needs map phase, V2X or a second camera) |
| H-15 | Light colour plausibility: hesitation at a real red-to-green change | The filter delays every true change to GREEN by n_green (3.0 s), so the ego waits at a green and may be rear-ended or lose progress. A GREEN at first sight, or after a dropout longer than n_keep (5.0 s), is treated the same way | S2 / E4 / C2 | The delay is the price of the filter and is accepted at n_green = 3.0 s (PROPOSED, not retuned); a light that leaves the frame is remembered n_keep = 100 frames | `finalfix-report.md` (sim): resume at a real red-to-green change 1.65 s without the filter and 4.60 s with it (+2.95 s); trip to 30 m past the line 48.05 s and 51.00 s (+2.95 s). Rear-end exposure at a green is not measured. Status: MISS, kept as measured |

Two limits of this section. First, the thresholds of the health monitor are design values, not tuned values
(`w2-route-health-report.md`). Second, the 21 fault runs of the three actor-free scenarios do not exercise the shield
(0 changed ticks); `shield_scenario()` (FS-braking-lead-50) does, with 32 changed ticks and no collision
(`p6fix-report.md` section 1, `adas/tests/test_p6_faults.py::test_shield_in_loop_is_not_vacuous`).
