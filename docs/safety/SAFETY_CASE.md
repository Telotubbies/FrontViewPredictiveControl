# Structured Safety Case Outline (UL 4600 Style)

> **Status:** ADOPTED Engineering Outline (2026-12-07) — Governed by [`docs/process/SDLC.md`](../process/SDLC.md) §11  
> **Maturity Tag:** **`[SIM-CARLA, not validated]` — NOT ROAD-READY. NOT A CERTIFICATION ARTIFACT. NOT EVIDENCE OF ISO 26262, ISO 21448, OR UL 4600 COMPLIANCE (`DOC-01`).**
>
> **Important Notice:** All claims, arguments, and evidence in this document apply **strictly to the simulated item** (the `adas/` Python/native stack executing inside the surrogate physics harness `adas/sim/` and CARLA 1.0). No hardware-in-the-loop, proving-ground, or public-road validation has been performed.

---

## 1. Why a UL 4600 Claims–Arguments–Evidence (CAE) Safety Case?

Traditional automotive safety assurance (ISO 26262 alone) assumes deterministic software where requirements trace cleanly to line-level code coverage. FrontViewPredictiveControl includes **learned neural networks** (U-Net lane segmentation, PointPillars 3D LiDAR detection, YOLO26n, MTR-lite trajectory prediction) operating in complex multi-agent CARLA traffic. For ML-enabled autonomous/assisted driving systems, **UL 4600** provides a structured **Claims -> Arguments -> Evidence** (CAE) framework that explicitly requires:

1. **Bounded Claims:** Every safety claim must state its exact ODD and maturity tag (`[SIM-SURROGATE]` or `[SIM-CARLA, not validated]`) so simulation evidence is never mistaken for road-readiness.
2. **Explicit Argument Structure:** Linking claims to concrete engineering strategies (defense-in-depth, hexagonal truth isolation, fault-injection verification, non-regression gating) exposes logical gaps before deployment.
3. **Traceable, Executable Evidence:** Every leaf claim points directly to real pytest suites, fault-injection runners (`adas/sim/fault_suite.py`), and versioned CARLA evaluation reports (`docs/reports/`).
4. **Mandatory Disconfirming Evidence & Open Gaps (Anti-Confirmation Bias):** Unlike marketing summaries, a UL 4600 safety case **must** surface failing metrics, unmitigated triggering conditions, and unresolved hazards prominently (§4 below).

---

## 2. Top-Level Safety Case Structure

```mermaid
flowchart TD
    C0["C0: adas stack operates safely within its defined CARLA 1.0 & surrogate simulation ODD<br/>[SIM-CARLA, not validated — NOT road-ready]"]
    C0 --> C1["C1: Safety requirements, HARA, and V-model traceability are complete and governed"]
    C0 --> C2["C2: Lateral & longitudinal control remain bounded with non-overridable AEB & RSS envelopes"]
    C0 --> C3["C3: Runtime faults are detected by M1-M9 & health monitors and transition deterministically to MRM / SAFE_STOP"]
    C0 --> C4["C4: REAL sensor-only path is free of simulator truth leaks and mitigates known ML/SOTIF failure modes"]
    C0 --> C5["C5: Closed-loop simulation, parity, and latency gates prevent silent regressions"]

    C1 --> E1["E1: SDLC.md, REQ_ADAS_V1.md, HARA.md, REQUIREMENTS_TRACE.md, test_safety_docs.py, test_sdlc_gates.py"]
    C2 --> E2["E2: test_mpc.py, test_handover.py, test_longitudinal.py, test_aeb.py, test_rss.py, test_m7_safety.py, test_compliance.py"]
    C3 --> E3["E3: test_statechart.py, test_loc_monitor.py, test_perception_health.py, adas/sim/fault_suite.py, test_p6_faults.py"]
    C4 --> E4["E4: test_sensor_only.py, test_light_plausibility.py, test_bev_fusion.py, SOTIF_TRIGGERING_CONDITIONS.md, models/manifest.yaml"]
    C5 --> E5["E5: tools/parity/ (ident.py, cmp_ident.py), tools/profile_loop.py, CARLA 36-route + 4-holdout reports (docs/reports/)"]
```

---

## 3. Claims -> Arguments -> Evidence Matrix

### Claim `C0` (Top-Level Goal)
- **Claim:** Within its strictly scoped simulation ODD (surrogate physics harness `adas/sim/` and CARLA 1.0 36 non-holdout + 4 holdout routes, speeds up to `90 km/h`, `dt = 0.05 s`), the `adas` stack prevents hazardous vehicle behaviors via bounded control, independent AEB/RSS safety envelopes, deterministic fault-to-MRM supervision, and uncorrupted sensor-only verification. **`[SIM-CARLA, not validated]` — NOT road-ready.**
- **Decomposition Strategy:** Argued over five orthogonal pillars (`C1`–`C5`), plus an explicit ledger of open gaps and disconfirming evidence (§4).

---

### Claim `C1` — Requirements, HARA & V-Model Governance
- **Argument `A1`:** Safety behavior is engineered under an Iterative / V-Model Hybrid SDLC (`docs/adr/0001-iterative-v-model-sdlc.md`) with explicit role separation (author never approves own Gate **G3**; Safety Owner co-signs **G2** and **G5** for safety-class changes), measurable requirements (`REQ_ADAS_V1.md`), mapped hazards (`HARA.md` H-01–H-15), and automated documentation/traceability checks.
- **Evidence:**
  - Process & Governance: [`docs/process/SDLC.md`](../process/SDLC.md), [`docs/adr/0001-iterative-v-model-sdlc.md`](../adr/0001-iterative-v-model-sdlc.md), [`.claude/agents/README.md`](../../.claude/agents/README.md).
  - Requirements & HARA: [`docs/requirements/REQ_ADAS_V1.md`](../requirements/REQ_ADAS_V1.md), [`docs/safety/HARA.md`](HARA.md), [`adas/safety/docs/ITEM_DEFINITION.md`](../../adas/safety/docs/ITEM_DEFINITION.md), [`adas/safety/docs/HARA_DRAFT.md`](../../adas/safety/docs/HARA_DRAFT.md), [`adas/safety/docs/REQUIREMENTS_TRACE.md`](../../adas/safety/docs/REQUIREMENTS_TRACE.md).
  - Automated Verification:
    - `adas/tests/test_safety_docs.py` (`test_every_safety_draft_carries_the_banner`, `test_every_exit_row_has_a_status_and_cites_a_report`, `test_hara_links_new_hazards_to_mechanisms`, `test_every_cited_test_exists`).
    - `adas/tests/test_sdlc_gates.py` (enforces SDLC doc map, ADR sections, manifest schema, parity, and loop latency profiling in CI).
- **Status:** `[SIM-SURROGATE]` — **Satisfied for simulation governance.**

---

### Claim `C2` — Bounded Control, Smooth Fallback, and Non-Overridable AEB / RSS Envelopes
- **Argument `A2`:** Nominal lateral control (`lateral_mpc.py`) and longitudinal control (`acc.py`, `speed_planner.py`) cannot emit unbounded actuator commands because: (a) solver failure is reported explicitly (`ok=False`) and falls back smoothly (`MPC -> LQR -> Pure Pursuit`) without steering steps; (b) `arbiter.py` is the **single writer** of `ActuatorCmd`, enforcing physical/comfort envelopes (`envelope.py`) and guaranteeing that AEB braking is never reduced by any other function; and (c) the RSS layer (`rss.py` / `shield.py`) enforces mathematically derived longitudinal (`d_lon_min`) and lateral (`d_lat_min`) proper responses as the final layer before actuation.
- **Evidence:**
  - Lateral Control & Fallback (`LK-01..05`, `REQ-CTL-001`):
    - `adas/tests/test_mpc.py` (`test_closed_loop_converges_from_offset`, `test_input_constraints_always_hold`, `test_soft_lane_bound_is_feasible_when_violated`, `test_solver_failure_is_reported_not_hidden`).
    - `adas/tests/test_handover.py` (`test_source_switch_never_exceeds_delta_rate`).
    - `adas/tests/test_features_regulatory.py` (`test_comfort_delta_keeps_the_0p5s_mean_lateral_jerk_inside_5`, `test_mpc_plan_respects_the_lateral_jerk_window`).
    - `adas/tests/test_lateral_baselines.py`, `adas/tests/test_lat_jerk_speed.py`, `adas/tests/test_compliance.py`.
  - Longitudinal Control & AEB Non-Overridability (`ACC-01..05`, `AEB-01..05`, `SG-03`, `SG-04`):
    - `adas/tests/test_longitudinal.py` (`test_acc_gap_converges_to_time_gap_policy`, `test_acc_stop_and_go`, `test_acc_string_stability_computed`, `test_acc_off_and_cap_modes`, `test_curve_speed_respects_lateral_accel_closed_loop`).
    - `adas/tests/test_aeb.py` (`test_b_req_is_minimal_and_sufficient`, `test_stationary_lead_no_collision_ccrs`, `test_braking_lead_ccrb`, `test_latch_escalates_only_and_releases_after_clear`, `test_hold_at_standstill_until_lead_leaves_or_override`, `test_no_target_never_brakes`).
    - `adas/tests/test_m7_safety.py` (`test_delta_limit_bounds_lateral_accel`, `test_aeb_never_overridden_random`, `test_mrm_ramp_monotone_and_bounded`).
    - `adas/tests/test_crossing_aeb.py` (`test_surrogate_crossing_pedestrian_is_braked_without_collision`, `test_corridor_is_path_relative_so_a_same_lane_object_on_a_curve_is_in_path`).
  - Formal RSS Envelope & Behavior Safety (`SG-04`, `SG-05`):
    - `adas/tests/test_rss.py` (`test_d_lon_paper_value`, `test_lon_unsafe_brakes_and_safe_passes`, `test_lateral_blocks_steering_towards_object`, `test_d_lat_object_moving_towards_needs_more_gap`).
    - `adas/tests/test_safety_shield.py`.
    - `adas/tests/test_planning.py`, `adas/tests/test_planning_rules.py`, `adas/tests/test_planning_integration.py` (opt-in behavior planner gap & abort checks).
- **Status:** `[SIM-CARLA, not validated]` — **Partially satisfied** (surrogate/unit strong; see Open Gaps G1, G2, G3 in §4).

---

### Claim `C3` — Runtime Fault Detection & Deterministic Fail-Safe Supervision
- **Argument `A3`:** Single-point perception, localization, solver, timing, and signal faults are detected by pure-function monitors **M1–M9** (`monitors.py`, `loc_monitor.py`) and perception/light health checks (`perception_health.py`, `light_plausibility.py`), which drive a validated, single-transition-per-tick DNF Supervisor statechart (`statechart.py`: `ENGAGED -> DEGRADED -> MRM -> SAFE_STOP` / `FAULT`). Fault-handling behavior and shield non-bypass are continuously verified by closed-loop fault injection (`adas/sim/fault_suite.py`).
- **Evidence:**
  - Statechart Completeness & Determinism (`STM-01..03`):
    - `adas/tests/test_statechart.py` (`test_table_is_valid`, `test_exhaustive_against_oracle` — `100%` statechart transition coverage).
    - `adas/tests/test_m7_safety.py` (`test_monitor_solver_counter_and_overrun`, `test_driver_takeover_from_mrm`), `adas/tests/test_stack_wiring.py` (`test_m5_counts_a_real_overrun_only_when_measuring`).
  - Localization Integrity Monitor M9 (`LOC-01`, `REQ-LOC-001`):
    - `adas/tests/test_loc_monitor.py`, `adas/tests/test_loc_integration.py`, `adas/tests/test_loc_consistency.py`, `adas/tests/test_loc_replay.py`.
  - Closed-Loop Fault Injection & Non-Vacuous Shield Proof (`H-10`, `H-13`, `H-14`, `REQ-SAF-001`):
    - Runner: [`adas/sim/fault_suite.py`](../../adas/sim/fault_suite.py) — injects 8 fault modes (`camera_drop`, `camera_dark`, `latency_2x_budget`, `latency_2x_nominal`, `lane_conf`, `depth`, `light_red_as_green`, `light_green_as_red`) across 3 road geometries (`FS-straight-50`, `FS-arc-L250-50`, `FS-arc-R150-50`) plus `shield_scenario()` (`FS-braking-lead-50` with frozen perception and `-9 m/s²` braking lead).
    - Test Suite: `adas/tests/test_p6_faults.py` (`test_fault_outcome` 24 parametrized cases, `test_latency_nominal_continues_and_budget_stops`, `test_shield_in_loop_is_not_vacuous` proving crash without shield vs `0` collisions and `shield_bypass == 0` with shield, `test_bypass_check_detects_a_tampered_plant_input`, `test_light_glitch_runs_the_red_without_plausibility`).
  - HMI Escalation & Takeover (`HMI-01..03`):
    - `adas/tests/test_hmi.py`, `adas/tests/test_regulatory_integration.py` (`test_r171_rmf_deceleration_floor_hazard_lamp_and_stop`, `test_torque_override_hands_back_and_is_not_jerk_limited`), `adas/tests/test_cluster.py`.
- **Status:** `[SIM-SURROGATE]` — **Satisfied in surrogate fault suite; CARLA REAL fault matrix pending** (see Open Gap G5 in §4).

---

### Claim `C4` — Sensor-Only Truth Integrity & ML/SOTIF Risk Mitigation
- **Argument `A4`:** REAL evaluation evidence is uncorrupted because a hexagonal port/adapter boundary (`docs/adr/0002-sensor-only-truth-boundary.md`) blocks all simulator truth inside `--sensor-only` at both runtime (`TruthLeakError`) and static test time. Known ML/SOTIF insufficiencies (`SOTIF_TRIGGERING_CONDITIONS.md` TC-01–TC-08) are mitigated through multi-modal sensor diversity (camera + LiDAR PointPillars + front radar + unmatched LiDAR static obstacles + offline HD map), temporal light plausibility filtering, and model governance (`models/manifest.yaml`, disjoint training recipes in `data/recipes/`).
- **Evidence:**
  - Truth-Boundary Enforcement (`REQ-SYS-002`):
    - `adas/tests/test_sensor_only.py` (`test_loop_session_blocks_truth_but_allows_actuation`, `test_guarded_world_blocks_obs_and_actor_lists`, `test_forbidden_truth_placeholder_raises_on_any_use`, `test_drive_source_has_no_truth_calls`, `test_sensor_rig_take_does_not_read_vehicle_pose`).
    - Audit baseline: [`docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md`](../design/ADAS_SENSOR_ONLY_ARCHITECTURE.md) §1 (22-row audit L1–L22).
  - Multi-Modal Perception, Localization & Signal Safety (`REQ-PER-001`, `REQ-LOC-001`, `REQ-SAF-002`):
    - `adas/tests/test_perception_health.py` (`test_nominal_stays_ok_1000_ticks`), `adas/tests/test_light_plausibility.py`, `adas/tests/test_light_cam.py`, `adas/tests/test_bev_fusion.py`, `adas/tests/test_learned_models.py`, `adas/tests/test_lidar_loc.py`, `adas/tests/test_frenet_ekf.py`, `adas/tests/test_real_adapters.py`, `adas/tests/test_sync.py`.
    - SOTIF analysis: [`adas/safety/docs/SOTIF_TRIGGERING_CONDITIONS.md`](../../adas/safety/docs/SOTIF_TRIGGERING_CONDITIONS.md).
    - MLOps provenance & license compliance: `models/manifest.yaml`, `data/recipes/carla_det_v1.yaml` (no GPL/non-commercial in online path; no holdout leakage).
- **Status:** `[SIM-CARLA, not validated]` — **Partially satisfied** (truth guard solid; ML perception recall, TL model, and false-stop tuning remain open — see §4).

---

### Claim `C5` — Closed-Loop CARLA Validation, Non-Regression Parity & Real-Time Discipline
- **Argument `A5`:** New features and native C++/Rust migrations cannot silently regress baseline safety because every change ships opt-in behind a bit-identical baseline identity gate (`docs/adr/0003-opt-in-flags-and-parity-gate.md`), defaults flip only after full 36-route CARLA SIM + REAL validation (`>= 2` seeds to address traffic non-determinism), 4 holdout routes are isolated for release-only evaluation, thresholds are never lowered, and loop latency is tracked continuously against `p99 < 45 ms`.
- **Evidence:**
  - Parity & Opt-In Isolation (`REQ-SYS-003`):
    - `tools/parity/ident.py`, `tools/parity/cmp_ident.py`, `adas/tests/test_sdlc_gates.py`, `adas/tests/test_m6_flags.py`, `adas/tests/test_planning_integration.py` (`test_default_config_keeps_the_stack_behaviour_free`), `adas/tests/test_p6_faults.py` (`test_shield_off_is_the_default_and_logs_no_shield_columns`).
  - Latency Profiling (`REQ-PERF-001`):
    - `tools/profile_loop.py` (CPU surrogate tick profiler verified in CI).
  - Closed-Loop CARLA 1.0 Evaluation (`REQ-SYS-001`):
    - Route definition: `adas/eval/routes_v1.json` (36 non-holdout + 4 `holdout: true` routes).
    - Evaluation harness & report template: `adas/eval/leaderboard.py`, `adas/tests/test_eval_leaderboard.py`, `docs/reports/TEMPLATE.md`, and dated campaign reports under `docs/reports/`.
    - CI Enforcement: `.github/workflows/adas-ci.yml`.
- **Status:** `[SIM-CARLA, not validated]` — **In progress** (full 36-route `suite_final` running; Python REAL latency `p99` currently MISS — see Open Gaps G2, G4 in §4).

---

## 4. Disconfirming Evidence & Open Safety Gaps (UL 4600 Mandatory Ledger)

In accordance with UL 4600 honesty rules and SDLC §8 ("Acceptance thresholds are never lowered to pass; misses are reported as misses"), the following **open gaps and disconfirming measurements** currently **block** any claim of full V1 REAL completion (and permanently preclude any road-readiness claim):

| Gap ID | Linked Claim / Hazard | Disconfirming Evidence / Current Miss | Impact | Planned Closure Path |
|---|---|---|---|---|
| **G1** | `C2` / `H-01`, `SG-01` (ASIL-D guidance) | Single lateral command channel; no independent road-plausibility cross-check beyond physical limits `M7` (`HARA_DRAFT.md` §3 & §4). | Unintended MPC steering inside `6 m/s²` envelope is not caught by an independent monitor. | Architectural review + independent lane-corridor command plausibility check in Rust `adas-monitors` (Migration Phase 4). |
| **G2** | `C2`, `C5` / `H-05`, `REQ-SAF-001` | 5 REAL collisions occurred prior to RSS landing (`ROADMAP.md` Stream 1 Step 1); RSS landed (`1f55616`, `9599a6c`) but full 36-route REAL collision count is not yet re-verified (`suite_final` running). Additionally, in crossing-VRU CARLA runs, 2/6 sudden-cyclist cases collided and the CARLA plant delivered `-6.5 m/s²` vs `-8 m/s²` AEB demand (`HARA_DRAFT.md` §3 H-05). | `0` collisions acceptance criterion (`REQ-SAF-001`) not yet proven on 36 REAL routes; braking authority mismatch undermines AEB margin. | Complete `suite_final` 36-route SIM+REAL run (`>= 2` seeds), calibrate accel-to-pedal map, verify direct LiDAR/radar AEB backup + VRU precautionary slowdown. |
| **G3** | `C4` / `H-09`, `H-10`, `H-14`, `REQ-PER-001` | Offline perception recall misses exit targets: YOLO recall `0.667` vs `>= 0.80` (`pacc-report.md`); PointPillars car recall `0.66` (`ROADMAP.md`); monocular depth `AbsRel 0.213` vs `<= 0.15`; ResNet-18 traffic-light classifier weak; single-camera `light_plausibility` cannot catch persistent false-green `> 3.0 s` (`H-14`). | Higher reliance on radar/LiDAR fallback and conservative stops; persistent TL misreads remain an unmitigated SOTIF residual risk. | Improve PointPillars/YOLO training recipes (`data/recipes/`), prioritize radar/LiDAR fusion, improve TL crop dataset, document single-camera TL limit permanently. |
| **G4** | `C5` / `REQ-PERF-001`, `TC-07` | Current Python **REAL** loop latency is **`~75–85 ms` p99** against the **`< 45 ms` p99** requirement (`CPP_RUST_MIGRATION.md` §1). | Exceeds `50 ms` 20 Hz period; risks `M5` overrun trips and adds unmodeled stopping distance. | C++/Rust Migration Phase 1 (`adas_perception::LaneDetector` + `PointPillars` on TensorRT C++20) -> target `< 45 ms` p99. |
| **G5** | `C3`, `C4` / `H-12`, `H-08` | `perception_health` thresholds are untuned (`PH:lane_conf` caused `22–24%` `SAFE_STOP` ticks in `p47-report.md`); no physical DMS sensor exists (`H-08`, `hmi_enabled` default `False`); `fault_suite.py` runs in surrogate sim rather than full CARLA REAL; CARLA runs are non-deterministic (`HARA_DRAFT.md` §5). | High false-stop rate if `perception_health` is turned on blindly; driver unavailability is unmonitored; single CARLA runs are anecdotal. | Tune `perception_health` thresholds against CARLA logs, require `>= 2` seeds per SDLC §8, keep ODD explicitly restricted to supervised simulation. |
| **G6** | `C0` / Global (`DOC-01`) | Zero physical vehicle testing, zero HIL testing, fixed friction `mu` (`TC-06`), no ASIL decomposition or DFA/FFI analysis. | **System is strictly simulation-only and NOT road-ready.** | Permanent scope boundary for V1; any future vehicle deployment requires a full hardware safety program outside this repository's current scope. |

---

## 5. Safety Case Maintenance & Sign-Off Rules

1. **Continuous Living Document:** Every `Safety` or `Default change` PR (SDLC §12) MUST check whether it invalidates an argument (`A1`–`A5`), adds new evidence, or opens/closes a row in §4.
2. **Release Gate (G5 / G6):** Before tagging any `vX.Y.Z` release on `main`, the **Safety Owner** and **QA Reviewer** review this Safety Case alongside the latest 36-route + 4-holdout CARLA report in `docs/reports/` to verify that all claimed evidence is current, passing, and accurately tagged (`[SIM-CARLA, not validated]`).
3. **No Silent Greenwashing:** Open gaps in §4 may only be marked closed when backed by a committed, passing test ID or dated `docs/reports/YYYY-MM-DD-*.md` evaluation report with commit hash and `>= 2` seeds.
