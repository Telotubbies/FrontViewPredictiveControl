DRAFT - NOT REVIEWED - NOT A SAFETY CASE - NOT EVIDENCE OF COMPLIANCE

# Requirements trace (draft)

## 1. How to read this table

This is an engineer's draft. It traces requirements that the repository states or implies to the
code that implements them and to the tests that exercise them. It does not certify anything. A
status of IMPLEMENTED-SIM means "the behaviour exists and has a simulation test", not "the
requirement is satisfied for a vehicle". No row is compliant, approved or type-approved.

Sources are used as subject labels only. The text of UN R79, UN R171, UN R152, EU 2021/646,
ISO 15622 and the Thai Land Traffic Act was not consulted while writing this table, so no
clause-level requirement, numeric limit or test procedure is claimed. Where a requirement needs a
clause-level reading, the note says so and the row stays open. Internal requirement IDs (SIM, PER,
CTL, STM, SAF, ADS) are the project's own, from `docs/project_design/REQUIREMENTS_SPECIFICATION.md`.

The repository's own reading of the Thai Act maps s.36 to a 30 m signal distance before a change of
direction and s.44-49 to overtaking and lane use (`adas/planning/rules.py:15-20`). Rows about a
statutory speed limit therefore do not claim a section number, because that mapping has not been
verified here.

Status legend:

* IMPLEMENTED-SIM: code exists, is called by the simulated stack where the requirement is part of
  the tick, and a simulation test exercises the stated behaviour.
* PARTIAL: code exists but is not integrated, not exercised in the closed loop, or covers only
  part of the requirement.
* MISSING: no implementation in `adas/`.
* IN PROGRESS: work owned by a concurrent task; the status is not a completion claim.

Files under `adas/` were being edited by other tasks while this table was produced, so line numbers
refer to one working-tree snapshot. The named function or class is the stable anchor. The status
column is deliberately one of the four words above; the reason for a PARTIAL, MISSING or IN PROGRESS
row is in section 3.

Implementation citations are file:line. Test citations name the test file and the test function.
The citations were re-checked line by line against the working tree on 27 Nov 2026.
Every test named in this table was run on that tree with

    C:/Users/Gigabyte/.venvs/fvpc_adas/Scripts/python.exe -m pytest -c adas/pytest.ini --rootdir . <test files> -q -p no:cacheprovider

and passed (see section 5). A test that does not exist or does not pass is not cited.

## 2. Trace table

| ID | Requirement (short) | Source | Workstream | Implementation | Test | Status |
|---|---|---|---|---|---|---|
| LK-01 | Track the lane centre with a Frenet MPC inside steering and rate limits | UN R79 | - | `adas/control/lateral_mpc.py:240`, constraints `adas/control/lateral_mpc.py:148-192` | `adas/tests/test_mpc.py` (`test_closed_loop_converges_from_offset`, `test_input_constraints_always_hold`) | IMPLEMENTED-SIM |
| LK-02 | Keep the soft lane bound feasible under a large offset | UN R79 | - | `adas/control/lateral_mpc.py:46`, `adas/control/lateral_mpc.py:179-188` | `adas/tests/test_mpc.py` (`test_soft_lane_bound_is_feasible_when_violated`) | IMPLEMENTED-SIM |
| LK-03 | Report a solver failure instead of hiding it | internal CTL-05 | - | `adas/control/lateral_mpc.py:265-268` | `adas/tests/test_mpc.py` (`test_solver_failure_is_reported_not_hidden`) | IMPLEMENTED-SIM |
| LK-04 | Switch lateral source without a steering step | internal CTL-07 | - | `adas/arbitration/arbiter.py:141` | `adas/tests/test_handover.py` (`test_source_switch_never_exceeds_delta_rate`) | IMPLEMENTED-SIM |
| LK-05 | Bound steering by a speed-dependent lateral-acceleration envelope and a 0.5 s mean lateral-jerk bound | UN R79, UN R171 | - | `adas/safety/envelope.py:41-49`, `adas/safety/envelope.py:52-56`, `adas/safety/envelope.py:78-92`, `adas/control/lateral_mpc.py:62` | `adas/tests/test_m7_safety.py` (`test_delta_limit_bounds_lateral_accel`); `adas/tests/test_features_regulatory.py` (`test_comfort_delta_keeps_the_0p5s_mean_lateral_jerk_inside_5`, `test_mpc_plan_respects_the_lateral_jerk_window`) | IMPLEMENTED-SIM |
| LK-06 | Lane keeping with a noisy lane estimate instead of truth | UN R79, internal CTL-10 | - | `adas/sim/sensors.py:38-46`, `adas/sim/sensors.py:77-104` | `adas/tests/test_pipeline.py`; lane-keeping cases in `adas/tests/test_m8_scenarios.py` | PARTIAL |
| LDW-01 | Warn before a line crossing with hysteresis and a minimum on-time | EU 2021/646 | - | `adas/features/ldw.py:81-92`, `adas/features/ldw.py:118-131` | `adas/tests/test_m6_features.py` (`test_ldw_warns_at_tlc_threshold_before_crossing`, `test_ldw_hysteresis_and_min_on_time_prevent_chatter`) | IMPLEMENTED-SIM |
| LDW-02 | Suppress the warning on the indicated side, release on indicator use | EU 2021/646 | - | `adas/features/ldw.py:122-130` | `adas/tests/test_m6_features.py` (`test_ldw_silent_with_indicator_on_departure_side_only`, `test_ldw_indicator_during_warning_releases_immediately`) | IMPLEMENTED-SIM |
| LDW-03 | Warn when the outer body edge is 0.3 m past the lane marking (distance backstop) | EU 2021/646 | S | `adas/features/ldw.py:95-106`, `adas/features/ldw.py:116-130` | `adas/tests/test_features_regulatory.py` (`test_ldw_distance_criterion_fires_when_the_edge_is_0p3m_past_the_marking`, `test_ldw_warns_strictly_before_the_0p3m_overhang`) | IMPLEMENTED-SIM |
| LKA-01 | Apply a bounded, rate-limited corrective steering overlay | EU 2021/646 | S | `adas/features/ldw.py` (`lka_step`), called by `adas/sim/pipeline.py` when `lka_enabled` (opt-in, STANDBY only) | `adas/tests/test_m6_features.py` (`test_lka_prevents_departure_on_plant`); `adas/tests/test_stack_wiring.py` (`test_lka_overlays_the_driver_angle_only_when_enabled_without_intent`) | IMPLEMENTED-SIM |
| ACC-01 | Hold a constant time gap behind a lead with stop-and-go | ISO 15622 | - | `adas/features/acc.py:78-81`, `adas/features/acc.py:84-105` | `adas/tests/test_longitudinal.py` (`test_acc_gap_converges_to_time_gap_policy`, `test_acc_stop_and_go`) | IMPLEMENTED-SIM |
| ACC-02 | Keep the following loop string stable with the chosen gains | ISO 15622 | - | `adas/features/acc.py:1-19` | `adas/tests/test_longitudinal.py` (`test_acc_string_stability_computed`) | IMPLEMENTED-SIM |
| ACC-03 | Cap ACC in DEGRADED and inhibit it outside the engaged states | internal ADS-04 | - | `adas/sim/pipeline.py:418`, `adas/sim/pipeline.py:505`, `adas/features/acc.py:88-96` | `adas/tests/test_longitudinal.py` (`test_acc_off_and_cap_modes`) | IMPLEMENTED-SIM |
| ACC-04 | Offer selectable time gaps, each at least 0.8 s, default 1.8 s | ISO 15622 | S | `adas/features/acc.py:27`, `adas/features/acc.py:41-62` | `adas/tests/test_features_regulatory.py` (`test_acc_gaps_validation_default_and_below_2s_information`, `test_acc_every_selectable_gap_is_used_in_the_distance_law`) | IMPLEMENTED-SIM |
| ACC-05 | Tell the driver when the selected gap is below 2 s | UN R171 | S | flag `adas/features/acc.py`, shown by `adas/hmi/cluster.py` (`cluster`) | `adas/tests/test_cluster.py` (`test_nothing_active_is_silent_and_gap_notice_needs_acc`) | IMPLEMENTED-SIM |
| AEB-01 | Compute the required deceleration and stage FCW, PARTIAL, FULL | UN R152 | - | `adas/features/aeb.py:96-136` | `adas/tests/test_aeb.py` (`test_b_req_is_minimal_and_sufficient`, `test_stationary_lead_no_collision_ccrs`, `test_braking_lead_ccrb`) | IMPLEMENTED-SIM |
| AEB-02 | Latch braking, escalate only, hold at standstill, release on a clear threat | UN R152 | - | `adas/features/aeb.py:166-184` | `adas/tests/test_aeb.py` (`test_latch_escalates_only_and_releases_after_clear`, `test_hold_at_standstill_until_lead_leaves_or_override`) | IMPLEMENTED-SIM |
| AEB-03 | Never let another function override an AEB braking demand | UN R152 | - | `adas/arbitration/arbiter.py:91-94`, `adas/arbitration/arbiter.py:116-117` | `adas/tests/test_m7_safety.py` (`test_aeb_never_overridden_random`); property P3 in `adas/sim/metrics.py:169` | IMPLEMENTED-SIM |
| AEB-04 | Detect and respond to a pedestrian or cyclist in path | UN R152, EU 2021/646 | S | `adas/features/target_selection.py:19` (pedestrian kind accepted), `adas/features/target_selection.py:43-47` (path-relative corridor), `adas/features/target_selection.py:57-79` (predictive in-path), used by AEB only at `adas/sim/pipeline.py:394-400`; a cyclist is `ObjectKind.VEHICLE` (`adas/carla_bridge/world.py:17-19`) | `adas/tests/test_crossing_aeb.py` (`test_surrogate_crossing_pedestrian_is_braked_without_collision` - closed-loop surrogate crossing; `test_crossing_pedestrian_enters_in_time_is_a_candidate`, `test_corridor_is_path_relative_so_a_same_lane_object_on_a_curve_is_in_path`); the CARLA crossing-VRU runs are campaign output, not a test | PARTIAL |
| AEB-05 | Hold braking at FCW until the FCW lead time is met, unless the stop is unavoidable | UN R152 | S | `adas/features/aeb.py:60`, `adas/features/aeb.py:153-163` | `adas/tests/test_aeb.py` (`test_fcw_lead_delays_braking_by_0_8s`, `test_fcw_lead_timer_resets_when_fcw_is_lost`); `adas/tests/test_features_regulatory.py` (`test_aeb_holds_partial_full_until_the_fcw_lead_is_met`, `test_aeb_unavoidable_threat_brakes_immediately_and_flags_it`) | IMPLEMENTED-SIM |
| BSW-01 | Blind spot occupancy and closing-vehicle inhibit for a lane change | UN R171 | S | `adas/features/bsw.py` (`bsw_step`), called by `adas/sim/pipeline.py` when `bsw_enabled` (opt-in) | `adas/tests/test_m6_features.py` (`test_bsw_debounce_levels_and_lca_inhibit`); `adas/tests/test_stack_wiring.py` (`test_bsw_sees_a_vehicle_alongside_only_when_enabled`) | IMPLEMENTED-SIM |
| TSR-01 | Adopt a confirmed speed limit and bound the reference speed | Thai Land Traffic Act (speed limit; section not verified) | - | `adas/features/tsr.py`; CARLA signs from `adas/carla_bridge/world.py` (`route_signs`) | `adas/tests/test_m6_features.py` (`test_tsr_confirm_persist_supersede_reset`); `adas/tests/test_stack_wiring.py` (`test_tsr_forgets_its_limit_in_fault`); `adas/tests/test_carla_stack.py` (`test_route_signs_keep_only_valid_limits_on_the_route`) | IMPLEMENTED-SIM |
| SPD-01 | Slow for curvature with a braking envelope and a jerk limit | Thai Land Traffic Act (speed limit; section not verified) | - | `adas/features/speed_planner.py:47-104` | `adas/tests/test_longitudinal.py` (`test_curve_speed_respects_lateral_accel_closed_loop`) | IMPLEMENTED-SIM |
| PLN-01 | Accept a lane-change gap only when the RSS distance, the R79-style critical distance and TTC allow it | UN R79, UN R171 | R | `adas/planning/behavior.py:21-37`, `adas/planning/behavior.py:196-286` | `adas/tests/test_planning.py` (`test_front_gap_boundary_is_safe_exactly_at_d_safe`, `test_overtake_sequence_keep_prepare_change_keep`); `adas/tests/test_planning_rules.py` (`test_r79_s_critical_hand_numbers`, `test_rear_gap_boundary_is_the_r79_critical_distance`, `test_rear_sensing_range_54_vs_56_m`) | IMPLEMENTED-SIM |
| PLN-02 | Abort a lane change when the gap becomes unsafe or permission is lost | UN R79, UN R171 | R | `adas/planning/behavior.py:460-480`, `adas/planning/behavior.py:483-496` | `adas/tests/test_planning.py` (`test_lane_change_aborts_when_the_rear_gap_becomes_unsafe`, `test_permission_loss_mid_change_aborts_to_the_origin_lane`); `adas/tests/test_planning_integration.py` (`test_aborted_overtake_returns_to_the_origin_lane`) | IMPLEMENTED-SIM |
| PLN-03 | Evade only when AEB cannot stop and an adjacent lane gap is safe | internal (no external source) | R | `adas/planning/behavior.py:303-321` | `adas/tests/test_planning.py` (`test_evade_only_when_aeb_cannot_stop_and_the_adjacent_lane_is_free`, `test_evade_completes_into_the_adjacent_lane`); `adas/tests/test_planning_integration.py` (`test_evade_with_a_free_lane_has_no_overlap`, `test_evade_blocked_stays_in_lane_and_aeb_brakes`) | IMPLEMENTED-SIM |
| PLN-04 | Signal for at least 3 s and 30 m before the lateral motion, cancel after 7 s | UN R171, Thai Land Traffic Act s.36 | R | `adas/planning/behavior.py:223-234`, `adas/planning/behavior.py:427-457`, `adas/planning/behavior.py:106-117` | `adas/tests/test_planning_rules.py` (`test_signal_time_boundary_2_9_vs_3_1_s`, `test_signal_distance_boundary_29_vs_31_m`, `test_prepare_cancels_at_seven_seconds_without_a_start`, `test_indicator_is_on_through_the_manoeuvre_and_off_within_half_a_second`); `adas/tests/test_planning_integration.py` (`test_indicator_leads_the_lateral_motion`) | IMPLEMENTED-SIM |
| PLN-05 | Complete a lane change within the R79-style 5 s envelope and lateral budget | UN R79 | R | `adas/planning/lane_change.py:19-34`, `adas/planning/lane_change.py:77-110` | `adas/tests/test_planning.py` (`test_quintic_peak_lateral_acceleration_and_duration`); `adas/tests/test_planning_rules.py` (`test_lane_change_budget_is_the_lane_curvature_plus_one`, `test_lane_change_longer_than_five_seconds_is_refused`) | IMPLEMENTED-SIM |
| PLN-06 | Exercise the planner in the closed-loop stack | internal | R | `adas/sim/pipeline.py:315-347` (opt-in), `adas/sim/scenario.py:176-225` (behaviour-enabled catalogue) | `adas/tests/test_planning_integration.py` (`test_default_config_keeps_the_stack_behaviour_free`, `test_overtake_completes_without_actor_overlap`); `adas/tests/test_pipeline.py` (`test_stack_step_is_pure_with_behaviour_enabled`) | IMPLEMENTED-SIM |
| STM-01 | One explicit supervisor with guarded transitions and one transition per tick | internal STM-01 to STM-03 | - | `adas/supervisor/statechart.py:88-120` | `adas/tests/test_statechart.py` (`test_table_is_valid`, `test_exhaustive_against_oracle`) | IMPLEMENTED-SIM |
| STM-02 | Reach a safe state within 0.2 s of a detected fault | internal STM-04 | - | `adas/safety/monitors.py:70-128`, `adas/supervisor/supervisor.py:99-108` | `adas/tests/test_m7_safety.py`; property P6 in `adas/sim/metrics.py:208-231` | IMPLEMENTED-SIM |
| STM-03 | Ramp to a minimal-risk stop, then hold the brake | internal SAF-05 | - | `adas/arbitration/arbiter.py:95-107`, `adas/arbitration/arbiter.py:142` | `adas/tests/test_m7_safety.py` (`test_mrm_ramp_monotone_and_bounded`); fault scenarios in `adas/tests/test_m8_scenarios.py` | IMPLEMENTED-SIM |
| MON-01 | Monitor frame sync, lane, solver, overrun, exception, command, stall and collision | internal SAF-01, SAF-02 | - | `adas/safety/monitors.py:70-128` | `adas/tests/test_m7_safety.py` (`test_monitor_solver_counter_and_overrun`); `adas/tests/test_stack_wiring.py` (`test_m5_counts_a_real_overrun_only_when_measuring`) | IMPLEMENTED-SIM |
| LOC-01 | Gate the map consumers on localisation integrity | internal | - | `adas/safety/loc_monitor.py:140-164`, `adas/sim/pipeline.py:472-473` | `adas/tests/test_loc_monitor.py`; `adas/tests/test_loc_integration.py` | IMPLEMENTED-SIM |
| HMI-01 | Make FCW, LDW, the sub-2 s gap notice and degradation visible and audible to the driver | UN R152, UN R79, UN R171 | S | `adas/hmi/cluster.py` (banner text, tone, WAV track) | `adas/tests/test_cluster.py` (`test_each_warning_has_its_text_and_tone`, `test_aeb_run_warns_before_it_brakes_and_writes_sound`) | PARTIAL |
| HMI-02 | Monitor the driver and react to unavailability | UN R171 | T | `adas/hmi/driver_state.py:12-18` (scripted signals), `adas/hmi/escalation.py:121`, `adas/hmi/steering_torque.py:53`; wired through `adas/sim/pipeline.py:434-446` when `hmi_enabled` is set, driving `hmi_rmf` / `hmi_disengage` into the supervisor | `adas/tests/test_hmi.py` (`test_r171_hands_off_level_boundaries`, `test_override_boundary_and_reset`); `adas/tests/test_regulatory_integration.py` (`test_r171_rmf_deceleration_floor_hazard_lamp_and_stop`, `test_torque_override_hands_back_and_is_not_jerk_limited`) | IMPLEMENTED-SIM |
| HMI-03 | Let the driver take over and pass the command through | UN R171 | - | `adas/supervisor/statechart.py:105-106`, `adas/arbitration/arbiter.py:108-109` | `adas/tests/test_m7_safety.py` (`test_driver_takeover_from_mrm`) | IMPLEMENTED-SIM |
| LEG-01 | Operate the turn signal for a lane change | Thai Land Traffic Act s.36, s.44-49 | R, S | `adas/core/types.py` (`ActuatorCmd.indicator`, `hazard`), written by `adas/arbitration/arbiter.py` | `adas/tests/test_stack_wiring.py` (`test_driver_indicator_reaches_the_command`, `test_rmf_lights_the_hazard_lamp_on_the_command`) | IMPLEMENTED-SIM |
| LEG-02 | Respect the statutory speed limit through a limiter, not only a planner cap | Thai Land Traffic Act (speed limit; section not verified) | - | `adas/features/speed_planner.py:76-82`, `adas/sim/pipeline.py:415-416` (opt-in `legal_speed_cap` from `adas/planning/rules.py:46`), `adas/features/speed_planner.py:98-102` | `adas/tests/test_regulatory_integration.py` (`test_legal_speed_cap_bounds_the_closed_loop_speed`); `adas/tests/test_features_regulatory.py` (`test_speed_planner_v_legal_max_is_a_hard_cap`) | IMPLEMENTED-SIM |
| DOC-01 | Do not claim ISO 26262 or ISO 21448 compliance in project documents | internal SAF-06 | S | this draft set (`adas/safety/docs/`) | `adas/tests/test_safety_docs.py` (`test_every_safety_draft_carries_the_banner`; checks the banner, not the wording) | IMPLEMENTED-SIM |
| CMP-01 | Machine-check the regulation-derived limits (lateral acceleration, jerk, manoeuvre, indicator, AEB FCW lead and decel, speed cap) | UN R79, UN R152, UN R171, EU 2021/646, ISO 15622 | S | `adas/compliance/checks.py` (`evaluate_all`), called by `adas/carla_bridge/campaign.py` | `adas/tests/test_compliance.py` | IMPLEMENTED-SIM |

## 3. Notes on individual rows

LK-05. The comfort layer bounds the mean lateral jerk over a 0.5 s window, not the per-tick rate;
`comfort_delta` clamps `tan(delta)` against the applied angle one window earlier, and the physical
layer keeps the per-tick actuator rate and the speed-dependent magnitude limit. The MPC plans
inside the same window bound (`MpcConfig.j_lat_max`). This is a design target read from the
lateral-jerk wording of UN R79 rev4 / UN R171, not a certified limit.

LK-06. The test uses a noisy lane estimate. Camera steering exists since 3 Dec 2026 (`adas/perception/lane_cam.py`)
and does not meet the target: 2 of 6 CARLA routes drive the full run and one leaves its lane centre by
1.79 m (`MAP_LOCALIZATION_SLAM_DESIGN.md` section 11). The scenario criteria are applied to truth
`e_y` logged by the runner (`adas/sim/runner.py:167`), which is evaluation data, not a measurement.

LKA-01, BSW-01. Both are wired into `stack_step` behind opt-in flags (default off). The CARLA campaigns of
3 Dec 2026 ran with the flags off, so the evidence is unit and surrogate only.

ACC-05. The notice reaches the cluster view (HMI-01) and only while ACC is active.

AEB-04. A cyclist is still `ObjectKind.VEHICLE` in CARLA. CARLA campaign of 3 Dec 2026, 12 crossing cases on
Town10HD_Opt: 11 without collision, 1 collision (sudden cyclist, 60 km/h, 3.42 m/s at impact). The sudden
cyclist at 40 km/h stopped with a 0.00 m gap. The report's own bound, which includes the system latency,
says neither of these two was avoidable by braking alone. A precautionary slow-down near a VRU is not
implemented. PARTIAL: one matrix in one town, and no UN R152 matrix was run or read.
[SIM-CARLA, not validated]

TSR-01 and LEG-02. TSR forgets its limit in FAULT. In CARLA the signs come from the map data of the
route, not from a camera. `legal_speed_cap` is opt-in; the Thai limit remains a secondary source.

PLN-01 to PLN-06. The planner is implemented, unit-tested and, in the behaviour-enabled
configuration, exercised through the stack by `adas/tests/test_planning_integration.py`. The
default `StackConfig` keeps `behavior_enabled` False (`adas/sim/pipeline.py:128`), so the default
surrogate campaign and the CARLA campaign still run without it. The
stack now passes the solid-line flags (CARLA: the lane-change permission of the map), and the lamp
request reaches `ActuatorCmd`. The planning catalogue docstring still
says overtaking is on the left (`adas/sim/scenario.py:179-181`), while the default jurisdiction
keeps left and overtakes on the right (`adas/planning/rules.py:16-18`,
`adas/planning/rules.py:34`). The planner's evade state is documented as not abortable once
committed (`adas/planning/behavior.py:67-69`), which is a stated simplification with a safety
consequence.

STM-03. MRM holds the lane on the last lane estimate and ramps the acceleration to -3 m/s2
(`adas/arbitration/arbiter.py:95-107`). The steering source in MRM is MPC, then pure pursuit, then
LQR (`adas/arbitration/arbiter.py:36`). The safe stop uses the hand-brake flag
(`adas/arbitration/arbiter.py:142`).

MON-01. M5 receives the measured wall time in CARLA runs (`measure_compute`). Surrogate runs pass 0.0
to stay reproducible. The camera detector runs outside `stack_step`, so M5 does not see its time.

HMI-01 to HMI-03. `adas/hmi/cluster.py` turns a logged tick into
banner text and a tone, drawn in the overlay and written as a WAV file. HMI-01 stays PARTIAL: there is
no live sound, no haptic channel, the text is English only, and no driver study was made. The `adas/hmi` modules
are wired into `stack_step` behind `StackConfig.hmi_enabled` (default False): the DMS ladder
returns warning levels, an RMF request and a hand-back request, the torque estimate detects an
override, and the RMF request reaches the supervisor and the MRM deceleration floor
(`adas/sim/pipeline.py:434-446`, `adas/hmi/escalation.py:121`, `adas/hmi/steering_torque.py:53`).
The driver signals are scripted, not sensed. The stack also emits an FCW flag, an LDW state and a
lamp string for a planned manoeuvre (`adas/sim/pipeline.py:346`, `adas/sim/pipeline.py:581`).
Driver takeover is still only the boolean path through the supervisor plus the OR'd torque
override.

LEG-01. The single command carries `indicator` and `hazard`; CARLA applies them as vehicle lights.

LEG-02. `StackConfig.legal_speed_cap` (default False) hands `RulesConfig.v_legal_max` to the speed
planner as a hard cap (`adas/sim/pipeline.py:415-416`), and a closed-loop test bounds the speed
against it. It is opt-in, and the transcript of the Thai limit remains a secondary source.

DOC-01. A test checks that every draft carries the banner. It does not check the wording of claims.

CMP-01. The CARLA campaign calls the checker and reports failures without relaxing them. Full matrix:
49 passed, 17 failed (all `lat_jerk_0p5s_avg`, Town10HD_Opt). Validation matrix: 135 passed, 45 failed,
41 of them `lat_jerk_0p5s_avg` and 4 `lat_accel`. The lateral-jerk cause is OPEN. The surrogate catalogue does not call the checker.

## 4. Gaps that no status hides

* No requirement in this table has been verified against the text of the cited regulation.
* No live sound or haptic actuator exists, and the driver signals feeding the HMI ladder are
  scripted rather than measured.
* The planner is not part of the default closed-loop configuration; it is exercised only by a
  separate behaviour-enabled catalogue.
* The overrun monitor does not see the camera detector time.
* Perception is a surrogate, so every perception-dependent row is at best IMPLEMENTED-SIM and
  none of them supports a claim about a real sensor.
* No row has a confirmation measure, an independent review or a safety-case argument behind it.
* The lateral-jerk check fails in CARLA (CMP-01) and is not fixed.
* The AEB crossing prediction is a constant-velocity extrapolation; one of 12 CARLA crossing cases
  collides (AEB-04).

## 5. Test evidence of this snapshot

Update of 3 Dec 2026: rows LKA-01, ACC-05, BSW-01, TSR-01, MON-01, HMI-01, LEG-01, DOC-01 and CMP-01 and
their notes were revised. Line numbers in the other rows date from 27 Nov 2026 and were not re-checked; the
named function is the anchor. The whole `adas/tests` suite passed on PC A (799 passed, 1 skipped,
1 xfailed). The text below is the older snapshot.

Every test named in section 2 was executed on the working tree on 27 Nov 2026 with the command in
section 1. The files were

`test_mpc.py`, `test_handover.py`, `test_m7_safety.py`, `test_m6_features.py`,
`test_longitudinal.py`, `test_aeb.py`, `test_planning.py`, `test_planning_rules.py`,
`test_planning_integration.py`, `test_statechart.py`, `test_pipeline.py`, `test_m8_scenarios.py`,
`test_loc_monitor.py`, `test_loc_integration.py`, `test_frenet_ekf.py`, `test_hmi.py`,
`test_compliance.py`, `test_features_regulatory.py`, `test_regulatory_integration.py`,
`test_crossing_aeb.py`.

Result after the target-selection refresh: 514 passed, 0 failed (exit code 0) for the same 20
files. The previous snapshot of this table recorded 507 passed and 0 failed, and the one before that
491 passed and 1 failed (`test_mpc.py::test_solve_time_p99_under_5ms`, a wall-clock p99 threshold of
5 ms measured at 6.37 ms on a loaded machine). That test passed in this run too and no row cites it,
but it is a timing threshold on a shared machine, so it is not a settled pass.

`test_crossing_aeb.py` is mostly unit level: it exercises `predictive_in_path`, `nearest_in_path`,
the `v_rel_y` plumbing and the CARLA `actor_truth` projection, plus one closed-loop surrogate
crossing (`test_surrogate_crossing_pedestrian_is_braked_without_collision`) in which the pedestrian
starts moving about 1.5 s before the ego arrives and the ego stops short. No closed-loop cyclist case
exists in the surrogate catalogue; the CARLA crossing-VRU campaign rows quoted under AEB-04 are
campaign output, not part of this test run.

## 6. Roadmap exit criteria (P1-P8) trace, 4 Dec 2026

Source of the criteria: `docs/superpowers/plans/2026-12-04-fsd-math-ai-roadmap.md` section 4. Every row
cites the report file that holds its number. PENDING(<file>) means a measurement that was not done; no number is
written for it. Statuses here are PASS, MISS, PENDING, PARKED or NOT-IMPLEMENTED. They describe
simulation results only, like the statuses in section 2. PASS on a row means the stated exit number was
measured and met, not that the function is safe.

| ID | Exit criterion | Module | Test | Evidence | Status |
|---|---|---|---|---|---|
| EX-P1-1 | Detection recall >= 0.8 within 40 m (shadow vs truth) | `adas/perception/bench.py` (`detection_recall`), `adas/perception/ai_detector.py` | `adas/tests/test_bench.py::test_recall_range_and_radius` | `pacc-report.md`: recall 0.667 (96/144 visible truth objects within 40 m, IoU >= 0.3, yolo26n TRT, 421 frames from 5 sessions; Town10HD WetCloudyNoon s50 not collected) vs >= 0.8 | MISS |
| EX-P1-2 | Depth AbsRel <= 0.15 within 50 m after scale fit | `adas/perception/bench.py` (`depth_absrel`, `fit_depth_scale`) | `adas/tests/test_bench.py::test_absrel_masked`, `test_fit_depth_scale` | `pacc-report.md`: AbsRel 0.2126 vs <= 0.15, 421 frames, oracle-segmentation assisted (road pixels for the fit come from CARLA truth segmentation) | MISS |
| EX-P1-3 | Perception latency inside the slot budgets (detect 8 ms, depth 12 ms, road seg 10 ms), idle GPU | `adas/perception/bench.py` (`BUDGET_MS`, `time_model`) | `adas/tests/test_bench.py::test_time_model_percentiles_and_warmup` | `p10-bench-report.md`: yolo26n TRT FP32 2.08 ms p50, DA-V2-Small FP16 3.56 ms p50 (model only) | PASS |
| EX-P1-4 | Same latency with CARLA Low running (p50 and p99) | `adas/perception/bench.py` | `adas/tests/test_bench.py::test_cli_writes_json` | `pacc-report.md`: with CARLA Low running, yolo26n TRT p50 2.77 / p99 3.77 ms, DA-V2-Small FP16 p50 5.17 / p99 5.79 ms (n = 420), inside the 8 ms and 12 ms budgets. Road-seg slot and the total per tick not measured with CARLA. `m7-report.md`: PyTorch yolo26n panel spot readings 6.1 to 9.1 ms only, no p50/p99 | PASS |
| EX-P2-1 | Object BEV position RMSE <= 0.5 m at 20 m and <= 1.5 m at 50 m | `adas/perception/lift.py`, `adas/perception/geom_frame.py` | `adas/tests/test_lift.py::test_box_position_error_below_5cm` (synthetic only) | `pacc-report.md`: RMSE 3.510 m at 20 m (n = 28) vs <= 0.5; 26.54 m at 50 m (n = 120, median radial 2.47 m) vs <= 1.5 | MISS |
| EX-P2-2 | Lane lateral error <= 0.15 m at 30 m (ego and adjacent lanes) | `adas/perception/lane_cam.py` | `adas/tests/test_lane_cam.py` | `pacc-report.md`: ego lane mean abs 0.872 m at 30 m (PC B rerun 0.844 m, p95 2.443 m); lane found in 249 of 421 frames; vs <= 0.15. Adjacent lanes: NOT-IMPLEMENTED (`lane_cam` fits the ego lane only). Status is the measured ego-lane result | MISS |
| EX-P2-3 | Stop-line distance error <= 1.0 m at 20 m | `adas/perception/lane_cam.py` | `adas/tests/test_lane_cam.py` | `pacc-report.md`: NOT-IMPLEMENTED, there is no stop-line detector (exit <= 1.0 m at 20 m) | NOT-IMPLEMENTED |
| EX-P2-4 | Occupancy false-free rate < 1 % in the ego corridor | `adas/perception/occupancy.py`, `adas/perception/ground.py` | `adas/tests/test_occupancy.py::test_corridor_false_free_rate` | `pacc-report.md`: false-free 0 % (0 / 842 cells), oracle-segmentation assisted, truth = actor footprints only (no static objects), so a weak pass | PASS |
| EX-P3-1 | Prediction ADE <= 1.0 m and FDE <= 2.5 m at 3 s (vehicles) | `adas/prediction/predict.py` (`ade_fde`), `adas/perception/imm.py` | `adas/tests/test_prediction.py::test_metrics` | `pacc-report.md`: ADE 3.081 m vs <= 1.0 and FDE 4.787 m vs <= 2.5 at 3 s (n = 144; centre variant 3.536 / 6.489 m) | MISS |
| EX-P3-2 | ID switches < 1 per 100 m of route | `adas/perception/imm.py`, `adas/prediction/predict.py` (`id_switches`) | `adas/tests/test_imm.py::test_crossing_targets_no_id_switch` | `pacc-report.md`: 1.346 ID switches per 100 m (7 in 520 m; centre variant 1.923) vs < 1 | MISS |
| EX-P3-3 | Pedestrian crosswalk intent in prediction | `adas/prediction/predict.py` | none | `w2-track-report.md`: not implemented | PARKED |
| EX-P4-1 | Route completion >= 90 % on the CARLA route suite (>= 30 routes) | `adas/planning/route.py`, `adas/carla_bridge/route_adapter.py` | `adas/tests/test_route.py`, `adas/tests/test_w3_carla_wiring.py::test_plan_lane_route_snaps_xy_to_nearest_segment` | `p47-report.md`: suite of 36 routes, completion A 0.366 / B 0.361 / C 0.394 vs >= 0.9; 31 of 36 routes time out in A and B, about half of the stopped time is ENGAGED with v = 0 (vru-caution vs lattice-cap deadlock, not fixed), SAFE_STOP on lane confidence 22 to 24 % of ticks | MISS |
| EX-P4-2 | Zero collisions caused by ego | `adas/planning/lattice.py`, `adas/sim/pipeline.py` | `adas/tests/test_w3_sim_wiring.py::test_lattice_stopped_lead_no_collision` (one surrogate case only) | `p47-report.md`: ego-caused collisions A 0, B 1 (Town05_s38), C 0. Config B (yolo26n) misses the zero | MISS |
| EX-P4-3 | Red-light runs = 0 | `adas/planning/signals.py` | `adas/tests/test_signals.py` | `p47-report.md`: red-light runs 0 in A, B and C. Stop-sign violations not measured (no stop logic) | PASS |
| EX-P4-4 | Comfort: abs jerk <= 2.5 m/s^3 for 95 % of the route | `adas/planning/lattice.py`, `adas/planning/pjso.py` | `adas/tests/test_pjso.py::test_smooth_path_within_bounds_and_smoother_than_raw` | `p47-report.md`: comfort A 97.8 %, B 96.6 %, C 95.6 % of moving ticks with jerk <= 2.5 (car stopped about 45 % of ticks, so few moving ticks) | PASS |
| EX-P4-5 | Lattice lane change and overtake (d_end beyond +-1 m) | `adas/planning/lattice.py` | none | `w3-sim-report.md`: in-lane only, lane change stays with `behavior.py` | PARKED |
| EX-P5-1 | Lateral tracking error <= 0.2 m (p95) on the P4 scenarios | `adas/sim/tracking_eval.py` | `adas/tests/test_p5_tracking.py::test_suite_exit_numbers` | `p6fix-report.md` section 4: lat p95 within 0.2 m in all 16 scenarios, worst 0.146 m | PASS |
| EX-P5-2 | Speed tracking error <= 0.5 m/s (p95) | `adas/sim/tracking_eval.py` | `adas/tests/test_p5_tracking.py::test_suite_exit_numbers`, `test_cmd_metric_judges_against_the_rate_limited_reference` | `p6fix-report.md` section 4: PASS 16/16 against the commanded (rate-limited) reference. The raw-step number still misses 3/16: STR-arc-R100-step-60 0.557, STR-scurve-step-60 1.825, TSR-limit-60to40 3.225 m/s | PASS |
| EX-P6-1 | Fault-injection suite always ends in a safe stop | `adas/sim/fault_suite.py`, `adas/safety/perception_health.py` | `adas/tests/test_p6_faults.py::test_fault_outcome`, `test_latency_nominal_continues_and_budget_stops` | `p6fix-report.md` section 5: 24/24 (8 faults x 3 scenarios), no xfail. The light_red_as_green glitch is 2.5 s, shorter than n_green (3.0 s); a 5 s false green runs the red (`finalfix-report.md`), and a persistently wrong colour cannot be detected with one camera | PASS |
| EX-P6-2 | No shield bypass | `adas/safety/shield.py` | `adas/tests/test_p6_faults.py::test_shield_in_loop_is_not_vacuous`, `test_bypass_check_detects_a_tampered_plant_input` | `p6fix-report.md` section 1: bypass 0 on every tick; on FS-braking-lead-50 the shield changed 32 ticks (collision without it, none with it) | PASS |
| EX-P7-1 | Driving Score of config B >= 0.8 x config A | `adas/eval/leaderboard.py` | `adas/tests/test_eval_leaderboard.py` | `p47-report.md`: DS B 0.351 vs 0.8 x DS A 0.366 = 0.293. Passes only because both Driving Scores are far below useful | PASS |
| EX-P8-1 | FSD-style layers shown on a live run, screenshots saved | `adas/viz/fsd_layers.py`, `adas/ros/live_node.py` | `adas/tests/test_p8_fsd_layers.py` | `p8-report.md`: live run Town10HD_Opt, 40 s, FVPC_FSD=1, n = 800, max abs e_y 0.034 m, ENGAGED; RViz screenshots s25.png and s45.png saved. Banner, speed-ramp trajectory and lane lines seen; occupancy cells and prediction fans not identified in the two frames; layers are derived from the logged row | PASS |
| EX-P8-2 | Steering glyph and turn arrows drawn in the overlay | `adas/ros/live_node.py` | none | `progress.md` (Task V2): parked | PARKED |
| EX-P0-1 | M7/V4 live validation incl. hold-out routes and HMI sound | `adas/carla_bridge/run_carla.py` | none (live run) | `m7-report.md`: shadow availability >= 90 % MISS on all 4 routes; shadow e_y error max 1.40 to 1.77 m vs <= 0.70 MISS; control max abs e_y 2.030 m (T04 ClearNight) vs <= 0.70 MISS; T03 hold-out never engaged. Live drive and jerk matrix (90/90 runs, regression 180 pass) ran. HMI sound not validated here | MISS |

Notes on section 6:

* The P4 and P7 rows are filled from the 120-run PC B leaderboard (`p47-report.md`). Their tests named here are unit or surrogate
  tests and are not the exit measurement. EX-P4-2 is MISS because config B had one ego-caused collision. EX-P7-1 passes on Driving Scores of 0.351 and 0.366, far below a useful level.
* P1 to P3 rows use 421 frames from 5 sessions (`pacc-report.md`); Town10HD WetCloudyNoon s50 was not collected (TensorRT engine load OOM next to CARLA). EX-P1-2 and EX-P2-4 are oracle-segmentation assisted, not camera-only. EX-P2-3 and the adjacent-lane half of EX-P2-2 are NOT-IMPLEMENTED. No row is left PENDING.
* EX-P5-2 passes on the commanded (rate-limited) reference only; the raw-step number misses 3 of 16 and is kept in the row. EX-P6-1 passes with the 2.5 s glitch; the 5 s false green runs the red (a documented limit, HARA H-14).
* `progress.md` and the report files are in `.superpowers/sdd/2026-12-03-command-center/`.
