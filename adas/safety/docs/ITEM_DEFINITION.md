DRAFT - NOT REVIEWED - NOT A SAFETY CASE - NOT EVIDENCE OF COMPLIANCE

# Item definition (draft)

## 1. Status and scope of this document

This is an engineer's draft written for discussion. It follows the inputs normally needed for an
ISO 26262-3 item definition: the item's function, its boundary, its interfaces, the operating
conditions, the assumptions it relies on, and what is excluded. It is not a compliant item
definition, it has not been reviewed, and no result in this repository supports a compliance
claim.

Every statement about behaviour below is read from the code. Line numbers refer to the working
tree at the time of writing. Several of these files are being edited by other engineers while
this draft is written, so line numbers may move; the named function or class is the stable
anchor. The citations were re-checked line by line against the working tree on 27 Nov 2026, after
the target-selection frame fix (task Z) and the CARLA campaign that followed it, so a later tree
may have shifted a line again.

## 2. The item

The item is the Python package `adas/`, a math-first ADAS stack that is independent of the legacy
vision code in `src/` (`adas/__init__.py:1-5`). One control tick is: world observation in, one
actuator command out, all per-tick state carried in immutable memory (`adas/sim/pipeline.py:1-9`,
`adas/sim/pipeline.py:192-217`).

Within the package the item contains:

| Sub-function | Entry point | Notes |
|---|---|---|
| Lane-keeping lateral control (MPC) | `adas/control/lateral_mpc.py:240` | primary lateral source while ENGAGED |
| Lateral fallbacks (LQR, pure pursuit) | `adas/control/lqr.py:45`, `adas/control/geometric.py:61` | selected by the arbiter, `adas/arbitration/arbiter.py:33-37` |
| Adaptive cruise control (ACC) | `adas/features/acc.py:84` | selectable time gaps (default 1.8 s); demand is an upper bound, min'd by the arbiter |
| Autonomous emergency braking (AEB) | `adas/features/aeb.py:166` | stages FCW/PARTIAL/FULL/HOLD, latched; selects its target with the path-relative corridor test and, for AEB only, a predictive test over a 3.0 s horizon (`adas/features/target_selection.py:43-47`, `adas/features/target_selection.py:57-79`) |
| Lane departure warning (LDW) | `adas/features/ldw.py:109` | TLC plus a marking-distance backstop, hysteresis and minimum on-time; active 65 to 130 km/h (`adas/features/ldw.py:57-58`) |
| Lane keeping assist (LKA) overlay | `adas/features/ldw.py:159` | module and unit tests exist, but the simulator stack does not call it (`adas/sim/pipeline.py:64`, `adas/sim/pipeline.py:510`) |
| Traffic sign speed-limit consumer (TSR) | `adas/features/tsr.py:40` | called every tick in the stack (`adas/sim/pipeline.py:500`) |
| Blind spot warning / lane change inhibit (BSW) | `adas/features/bsw.py:90` | module and unit tests exist, but the stack does not call it |
| Behaviour planner (lane change, abort, evade) | `adas/planning/behavior.py:513` | opt-in and OFF by default (`adas/sim/pipeline.py:128`, `adas/sim/pipeline.py:318`) |
| Lateral reference for a manoeuvre | `adas/planning/lane_change.py:115` | quintic minimum-jerk offset, tracked by the MPC |
| Supervisor statechart | `adas/supervisor/statechart.py:88` | 8 states, 16 transitions, at most one per tick (`adas/supervisor/statechart.py:115-120`) |
| Guard computation and timers | `adas/supervisor/supervisor.py:99` | health, driver, vehicle, AEB into named booleans |
| Runtime monitors M1 to M8 | `adas/safety/monitors.py:70` | lane plausibility, age, solver, overrun, command, exception, stall, collision |
| Localisation integrity monitor M9 | `adas/safety/loc_monitor.py:140` | gates the map consumers in `loc_mode="est"` |
| Driver state and HMI escalation | `adas/hmi/escalation.py:121` | opt-in (`StackConfig.hmi_enabled`, default False); scripted `DriverSignals` in, warning levels and RMF/hand-back requests out |
| Safety envelope | `adas/safety/envelope.py:41-49` | comfort and physical clamps |
| Control arbiter | `adas/arbitration/arbiter.py:121` | the single writer of `ActuatorCmd` |

The supervisor states are INIT, STANDBY, ENGAGED, DEGRADED, MRM, SAFE_STOP, FAULT and SHUTDOWN
(`adas/supervisor/statechart.py:15-23`). The arbiter returns exactly one command per tick and
`None` only in SHUTDOWN (`adas/arbitration/arbiter.py:3-4`, `adas/arbitration/arbiter.py:121-124`).

## 3. Item boundary

Inside the boundary:

* the surrogate sensor models, the lane tracker and the localisation EKF
  (`adas/sim/sensors.py:38`, `adas/sim/sensors.py:77`, `adas/localization/frenet_ekf.py:345`);
* all features listed above, the monitors, the supervisor and the arbiter;
* the CARLA adapter that converts CARLA truth into the stack's `WorldObs`
  (`adas/carla_bridge/world.py:1-4`).

Outside the boundary:

* the vehicle plant and the scripted actor kinematics used to close the loop in simulation
  (`adas/vehicle/plant.py:1-9`, `adas/sim/runner.py:135-141`);
* CARLA itself, its map and its traffic manager;
* any real sensor, real actuator, pedal map or steering hardware. The CARLA acceleration-to-pedal
  mapping is explicitly PROPOSED (`adas/carla_bridge/bridge.py:63-70`);
* any HMI rendering or actuator. `adas/hmi` computes warning levels and requests, and the stack
  consumes them when `hmi_enabled` is set, but nothing produces a display, sound or haptic output;
* the legacy perception and training code in `src/` and `dsunet_training/`;
* driver monitoring by a real sensor. A `DriverSignals` sample is a scripted input
  (`adas/hmi/driver_state.py:12-18`) carried in `WorldObs` (`adas/sim/pipeline.py:183`); there is
  no camera, no hands-on sensor and no measurement of the driver. `DriverInput` still carries no
  hands, gaze or attention field (`adas/core/types.py:121-129`).

## 4. Interfaces

The item consumes the following data contracts. All are frozen dataclasses in
`adas/core/types.py` unless stated.

| Interface | Direction | Data | Evidence |
|---|---|---|---|
| Driver commands | in | engage, disengage, takeover, indicators, speed setpoint, resets | `adas/core/types.py:121-129` |
| Lane estimate | in | `e_y`, `e_psi`, `kappa`, width, confidence, measurement time, validity | `adas/core/types.py:79-88` |
| Object tracks | in | range, lateral offset, relative speed, relative lateral speed, acceleration, size, kind, sign limit; the offset and its rate are path-relative | `adas/core/types.py:97-117` |
| Health | internal | fatal, recoverable, stall, collision, lane age, confidence, solver failures, localisation lost | `adas/core/types.py:132-143` |
| Driver signals (DMS) | in | hands on wheel, eyes on road, wheel torque, responsiveness (scripted) | `adas/hmi/driver_state.py:12-18` |
| Actuator command | out | road-wheel angle, acceleration, hand-brake flag | `adas/core/types.py:37-42` |
| World observation | in | truth projection, speed, yaw rate, actors, signs, poles, driver inputs, fault flags | `adas/sim/pipeline.py:163-189` |
| Stack output | out | command, state, transition, sources, feature outputs, health, behaviour lamp | `adas/sim/pipeline.py:220-245` |
| Stack configuration | in | every threshold and model parameter as a nested config dataclass | `adas/sim/pipeline.py:102-135` |
| Tick function | boundary | `stack_step(obs, mem, setup, cfg, rng, rng_loc)` | `adas/sim/pipeline.py:516` |
| CARLA truth adapter | in | ego motion, NPCs, crossing VRU, collision sensor, lane geometry | `adas/carla_bridge/world.py:1-4` |

The plant receives `ActuatorCmd` (`adas/vehicle/plant.py:115`). The command is applied outside
`stack_step` by the caller, and the MPC memory is then updated with the applied steering angle
(`adas/sim/pipeline.py:565-566`).

The tick passes the lane curvature to the planner (`adas/sim/pipeline.py:315-326`) but not the
solid-line flags, which therefore stay at their default `False` (`adas/planning/behavior.py:150-151`).
The logged lamp is the planner's own `indicator_cmd` (`adas/sim/pipeline.py:346`,
`adas/sim/pipeline.py:581`).

## 5. Operating conditions actually simulated

This section states the conditions the code has actually been exercised under, not a target ODD.
No runtime ODD monitor exists in the package: there is no road-type, weather, lighting or traffic
density estimator, and the scenario model has no field for them
(`adas/sim/scenario.py:72-94`).

| Aspect | Value in the simulated item | Evidence |
|---|---|---|
| Control period | 0.05 s | `adas/sim/pipeline.py:105` |
| Speed setpoints, surrogate catalogue | 30, 50 and 60 km/h lane keeping; 70 km/h manual LDW; 60 to 80 km/h ACC; 50 and 60 km/h AEB; 60 km/h TSR | `adas/sim/scenario.py:228-236`, `adas/sim/scenario.py:246-251`, `adas/sim/scenario.py:238-245`, `adas/sim/scenario.py:288-291`, `adas/sim/scenario.py:292-296` |
| Speed setpoints, planning catalogue | 60, 80 and 90 km/h setpoint, starting at 15 m/s so that T4 can engage | `adas/sim/scenario.py:150-156`, `adas/sim/scenario.py:176-225` |
| Engagement speed limit | 16.7 m/s (60 km/h) | `adas/supervisor/supervisor.py:27`, guard at `adas/supervisor/supervisor.py:75` |
| Road geometry | straight, R100 arcs, R80 S-curve, 50 m clothoid transitions | `adas/sim/scenario.py:102-115`, `adas/sim/scenario.py:228-236` |
| Curvature accepted by the monitor | `abs(kappa) <= 0.1 1/m` (R >= 10 m) | `adas/safety/monitors.py:21`, check at `adas/safety/monitors.py:51-56` |
| Maps, CARLA campaign | Town04_Opt and Town10HD_Opt, three spawn points per map of which the case matrix uses the first; the VRU cases run on Town10HD_Opt only | `adas/carla_bridge/campaign.py:82-86`, `adas/carla_bridge/campaign.py:107`, `adas/carla_bridge/campaign.py:202-225` |
| Speeds, CARLA campaign | 8.3 and 13.9 m/s matrix; 13.9 m/s for the full-stack cases; 40 s runs; the VRU grid adds a 20, 40 and 60 km/h ego cruise | `adas/carla_bridge/campaign.py:87-88`, `adas/carla_bridge/campaign.py:94`, `adas/carla_bridge/campaign.py:109` |
| Crossing VRU, CARLA campaign | one pedestrian (5 km/h) or one cyclist (15 km/h, a `carla.Vehicle`) crosses the ego lane on a 20/40/60 km/h ego grid, 4 s encounter, 1.5 m setback; a second geometry starts the VRU 4.0 s before the ego arrives (`l0 = u * 4 s`, i.e. 16.7 m for the cyclist, a spot that may be off the carriageway and is reported, not moved); every value PROPOSED | `adas/carla_bridge/campaign.py:107-120`, `adas/carla_bridge/world.py:32-39`, `adas/carla_bridge/campaign.py:136-138`, `adas/carla_bridge/world.py:209-225` |
| Lane width | 3.5 m | `adas/sim/sensors.py:30`, `adas/planning/lane_change.py:48` |
| Road surface | constant friction coefficient 0.9, flat road, no grade model | `adas/core/types.py:25`, `adas/vehicle/plant.py:1-8` |
| Objects | scripted vehicles and roadside signs (the actor model carries a `kind` field too); 150 m forward and 80 m rear sensor range | `adas/sim/scenario.py:19-36`, `adas/sim/scenario.py:28`, `adas/sim/sensors.py:33-34` |
| Object lateral geometry | straight-road station difference, stated as a simplification; lateral rate comes from the actor truth | `adas/sim/sensors.py:6-8`, `adas/sim/sensors.py:117` |
| Environment | no weather, lighting, visibility or temperature model | `adas/sim/scenario.py:72-94`, `adas/sim/sensors.py:23-34` |
| Traffic behaviour | scripted actors, not reactive | `adas/sim/scenario.py:1-6`, `adas/sim/runner.py:12` |
| Localisation | ground-truth mode, or EKF with synthetic roadside poles 25 m apart | `adas/sim/pipeline.py:426-427`, `adas/carla_bridge/world.py:23-24` |
| Infrastructure | surrogate: no traffic-light, stop-line or junction logic, the scenario model has no signal field. CARLA bridge: opt-in (`--lights`, `StackConfig.signals_enabled`, default False) stop for red and yellow lights on simulator truth, PROPOSED thresholds; no right turn on red, no stop or yield signs, no junction priority; an Off/Unknown light gives no demand | `adas/sim/scenario.py:72-94`, `adas/planning/signals.py`, `adas/carla_bridge/lights.py` |
| Driver signals, regulatory catalogue | scripted hands-off / eyes-off windows, two HMI profiles, torque overrides, legal speed cap (all opt-in) | `adas/sim/scenario.py:319-365`, `adas/hmi/escalation.py:47-65` |

The item therefore has no validated ODD. The table above is a description of the test envelope.

Open items in that envelope, as of this refresh:

* the crossing-VRU runs are not a settled result: two of the six sudden-emergence cases collided
  in the latest CARLA campaign and the impact speed of the same case differed between two runs of
  the same tree (section 3 of `HARA_DRAFT.md`, H-05);
* the visible-crossing cyclist cases produced no data at all, because the spawn point at
  `l0 = 16.7 m` is off the carriageway on Town10HD_Opt;
* the ego is still accelerating when those crossings start, so the 40 and 60 km/h cells are not
  steady-speed encounters;
* the lane curvature that the target selector sees is the estimated value, and the frame that
  `ObjectTrack` uses is a surrogate convention: a real detector would report range and bearing in
  the vehicle frame and no transform to the path frame exists (`adas/core/types.py:99-106`).

## 6. Assumptions and dependencies

1. The driver supervises the system at SAE Level 2 and remains able to take over. Takeover is a
   boolean input (`adas/core/types.py:124`) that drives T7 and T14
   (`adas/supervisor/statechart.py:100-103`), and STANDBY passes the driver command through
   (`adas/arbitration/arbiter.py:108-109`). Nothing measures whether the driver is actually able to
   take over: with `hmi_enabled` the tick runs a warning ladder on a scripted `DriverSignals`
   sample, without a camera or hands-on sensor, and the default configuration runs no ladder.
2. Perception is a surrogate. Lane and object measurements are ground truth plus Gaussian noise,
   with a configurable latency (`adas/sim/sensors.py:1-9`, `adas/sim/sensors.py:38-46`). No camera,
   radar or detector exists (`adas/carla_bridge/world.py:26-29`).
3. A map prior is available. In `loc_mode="est"` the prior may be deliberately shifted or its
   curvature scaled, and an M9 monitor gates whether the map is trusted
   (`adas/sim/scenario.py:43-47`, `adas/sim/pipeline.py:472-473`).
4. Vehicle parameters are a surrogate midsize sedan, not identified from CARLA
   (`adas/core/types.py:11-30`).
5. The control period is fixed and the overrun monitor is fed `compute_time = 0` in the closed
   loop, so it cannot fire there (`adas/sim/pipeline.py:42`, `adas/sim/pipeline.py:546`).
6. The plant is idealised: first-order steering and acceleration lags, rate limits, friction
   limited braking and no reverse (`adas/vehicle/plant.py:1-8`). AEB only supports forward motion
   and rejects negative speeds (`adas/features/aeb.py:105-106`).
7. One ego vehicle, one actuator writer, no redundancy and no second steering path
   (`adas/arbitration/arbiter.py:3-4`).
8. AEB predicts a crossing target with a constant-velocity lateral model over at most
   `t_pred_max = 3.0 s`; an object outside the corridor is a candidate when its predicted
   path-relative offset, swept over the window in which the ego occupies its station
   (`ego_length = 4.7 m`), overlaps the corridor (`adas/features/target_selection.py:27-29`,
   `adas/features/target_selection.py:57-79`). `ObjectTrack.y_rel` and `v_rel_y` are path-relative
   (`adas/core/types.py:99-111`), so the corridor test uses the offset directly and no curvature
   term enters (`adas/features/target_selection.py:43-47`); a vehicle lateral rate below 0.3 m/s
   is treated as zero (`adas/features/target_selection.py:50-54`). The horizon, the
   constant-velocity assumption, the deadband and the corridor width are PROPOSED values, not
   measured ones; ACC stays position-only (`adas/sim/pipeline.py:503-504`).

## 7. Out of scope

* Real perception, sensor fusion, sensor cleaning, occlusion handling and object classification.
* Real driver monitoring and any physical HMI output. The `adas/hmi` escalation is executed only
  when `hmi_enabled` is set, on scripted signals, and produces flags, not display, sound or
  haptics (section 3).
* Traffic-rule compliance at junctions. Only the opt-in red/yellow stop of the CARLA bridge exists
  (simulator truth, no compliance claim); stop lines are the landmark station, and stop and yield
  signs, right turn on red, junction priority, roundabouts and unprotected turns are not modelled.
* Pedestrian and cyclist detection as a certified class. The surrogate catalogue has no
  pedestrian or cyclist scenario. The CARLA campaign does have crossing-VRU cases (pedestrian and
  cyclist), the target selector accepts a `PEDESTRIAN` kind
  (`adas/features/target_selection.py:19`), and a cyclist reaches the stack only as a
  `Vehicle` (`adas/carla_bridge/world.py:17-19`): there is no cyclist kind.
* Parking, reversing, low-speed manoeuvring and trailer operation.
* Redundancy, fail-operational architecture, E/E hardware, and any actuator or power-supply
  failure mode.
* Weather, lighting, road-surface state and tyre state.
* Remote operation, fleet data, over-the-air update and cybersecurity.
* Certification, type approval, homologation and any claim of ISO 26262 or ISO 21448 compliance.

## 8. Related drafts

The hazard analysis is in `HARA_DRAFT.md`, the ISO 21448 oriented triggering-condition list in
`SOTIF_TRIGGERING_CONDITIONS.md`, and the requirement trace in `REQUIREMENTS_TRACE.md`. All three
carry the same draft status.
