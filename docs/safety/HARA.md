# Hazard Analysis and Risk Assessment (HARA) Summary

> **Status:** ADOPTED Engineering Summary (2026-12-07) — Governed by [`docs/process/SDLC.md`](../process/SDLC.md) §11  
> **Maturity Tag:** `[SIM-CARLA, not validated]` — **NOT ROAD-READY. NOT A CERTIFIED ISO 26262 HARA. NOT EVIDENCE OF COMPLIANCE (`DOC-01`).**
>
> **Authoritative Engineering Drafts:**
> - Detailed item boundary & interfaces: [`adas/safety/docs/ITEM_DEFINITION.md`](../../adas/safety/docs/ITEM_DEFINITION.md)
> - Full hazard rationales & measured failure histories: [`adas/safety/docs/HARA_DRAFT.md`](../../adas/safety/docs/HARA_DRAFT.md)
> - Functional insufficiencies & SOTIF triggering conditions: [`adas/safety/docs/SOTIF_TRIGGERING_CONDITIONS.md`](../../adas/safety/docs/SOTIF_TRIGGERING_CONDITIONS.md)
> - Fine-grained requirement & test traceability: [`adas/safety/docs/REQUIREMENTS_TRACE.md`](../../adas/safety/docs/REQUIREMENTS_TRACE.md)

---

## 1. Purpose and Safety Architecture Philosophy

This document provides the **adopted top-level HARA map** required by `docs/process/SDLC.md` §11, linking every identified vehicle-level and AI-perception hazard (`H-01`–`H-15`) to its Safety Goal (`SG-01`–`SG-11`), runtime monitor (`M1`–`M9`, `perception_health`, `light_plausibility`), dynamic safety layer (**RSS**, **AEB**, **Safety Envelope**), and **Supervisor statechart transition** (`INIT`, `STANDBY`, `ENGAGED`, `DEGRADED`, `MRM`, `SAFE_STOP`, `FAULT`, `SHUTDOWN`).

### Why This Layered Safety Architecture Was Chosen
Because FrontViewPredictiveControl combines **non-deterministic ML perception** (U-Net, YOLO26n, PointPillars, MTR-lite) with **numerical optimization** (Frenet MPC, lattice/PJSO) inside a closed-loop driving stack, safety cannot be entrusted to the primary planner or neural networks alone. We therefore apply four automotive safety-engineering principles:

1. **Defense-in-Depth (Independent Safety Envelopes):** Nominal control (`lateral_mpc`, `acc`, `lattice`) is wrapped by independent, deterministic mathematical safety layers — **AEB** (`adas/features/aeb.py`), **RSS proper response** (`adas/safety/rss.py`, `adas/safety/shield.py`), and physical/comfort clamps (`adas/safety/envelope.py`) — enforced at a single actuation chokepoint (`adas/arbitration/arbiter.py`).
2. **Pure-Function, Offline-Replayable Runtime Monitors (`M1`–`M9`):** `adas/safety/monitors.py` and `adas/safety/loc_monitor.py` are pure functions of logged inputs with immutable state (`MonitorMemory`). This makes every safety verdict deterministically replayable offline and verifiable by property tests.
3. **Data-Driven Deterministic Statechart (`adas/supervisor/statechart.py`):** Guard expressions are stored as inspectable DNF data tables rather than imperative `if/else` spaghetti, enabling automated table validation (`validate_table()`), exhaustive oracle verification (`test_statechart.py`), and guaranteed **at-most-one transition per tick**.
4. **Honest Exposure of Residual Gaps (ISO 26262 + ISO 21448 SOTIF):** Proposed ASIL tags (`QM` / `A`–`D`) are internal risk-prioritization guidance only. Known architectural mismatches (such as single-channel lateral steering under `SG-01`, physical braking shortfall in `H-05`, and lack of physical DMS in `H-08`) are kept explicitly open rather than papered over.

---

## 2. Item Scope & Assumptions (Summary of `ITEM_DEFINITION.md`)

- **Item:** The `adas/` stack (one tick = world/sensor observation in -> one `ActuatorCmd` out, immutable per-tick memory via `stack_step`).
- **Simulated ODD:** Surrogate physics harness (`adas/sim/`) and CARLA 1.0 (`SIM` and `REAL --sensor-only`), `dt = 0.05 s` (20 Hz), speeds up to `90 km/h` (default engagement guard `<= 16.7 m/s` / `60 km/h`), curvature `|kappa| <= 0.1 1/m`.
- **Critical Exclusions:** No real vehicle hardware, no real actuator/pedal map (CARLA accel-to-pedal map is `[PROPOSED]`), no physical HMI actuator, no real driver monitoring camera/torque sensor (`adas/hmi/driver_state.py` uses scripted inputs), no road exposure or field accident data.

---

## 3. Core Functional Hazards (`H-01`–`H-08`) -> Safety Goals -> Mitigations

Severity (`S0`–`S3`), Exposure (`E0`–`E4`), Controllability (`C0`–`C3`), and proposed ASIL tags are adopted from `adas/safety/docs/HARA_DRAFT.md` §2–§4 for engineering prioritization (**not certified**).

| Hazard ID | Malfunction & Hazardous Event | Proposed S / E / C / ASIL | Safety Goal | Runtime Monitors | Safety Envelopes / Functions | Supervisor Response | Open Gap / Residual Risk |
|---|---|---|---|---|---|---|---|
| **H-01** | **Unintended steering:** Lateral command mismatches road/driver intent; lane or road departure (60–90 km/h) | S3 / E4 / C3 / **ASIL-D** | **SG-01:** Shall not apply lateral control that the driver cannot safely counter | `M3` (lane plausibility `\|kappa\|<=0.1`, `\|e_y\|<=w`, `\|e_psi\|<=0.6`), `M7` (cmd finite & within `delta_max`), `M9` (loc integrity) | `envelope.py` (6 m/s² lat-accel cap, 0.5 s mean jerk bound), `arbiter.py` (rate limit), `rss.py` (blocks steering into laterally unsafe object) | `M3`/`M7` recoverable -> `DEGRADED` (`T5`); `M7` NaN -> `FAULT` (`T1`); `M9 loc_lost` -> `MRM` (`T6`/`T9`); driver takeover -> `STANDBY` (`T15`) | **Major open gap:** Single lateral path with no independent road-plausibility cross-check for an ASIL-D goal |
| **H-02** | **Missing steering:** Needed lateral correction not applied; drift out of lane (60–90 km/h) | S3 / E3 / C2 / **ASIL-B** | **SG-02:** Shall detect loss of lateral control capability and reach a defined degraded or minimal-risk state | `M2` (lane age `> 0.15 s`), `M3` (no/low-conf lane), `M4` (solver failure counter), `M5` (overrun `>= 3`), `M6` (exception) | `lateral_mpc.py` reports `ok=False` explicitly; `arbiter.py` falls back `MPC -> LQR -> Pure Pursuit` without steering step | `n_fail >= 1` / `f_rec` -> `DEGRADED` (`T5`); `n_fail >= max` / `t_deg_exceeded` / `lane_age_gt_max` / `frame_stall` -> `MRM` (`T6`/`T9`) -> `SAFE_STOP` (`T10`) | Relies on attentive driver takeover in fallback |
| **H-03** | **Excessive steering:** Over-correction overshoots lane or enters adjacent lane (60–90 km/h) | S3 / E4 / C2 / **ASIL-C** | **SG-01:** (Shared with H-01) Bound lateral magnitude, rate, and jerk | `M3`, `M7` | `envelope.py` (`comfort_delta` 0.5 s mean jerk `<= 5 m/s³`), `arbiter.py` per-tick rate limit, `MpcConfig.j_lat_max` | `M7` violation -> `DEGRADED` (`T5`) or `FAULT` (`T1`) | No quantitative bound tying correction magnitude directly to measured departure; verified in surrogate only |
| **H-04** | **Unintended braking:** False-positive braking up to AEB authority in traffic (50–90 km/h) | S3 / E3 / C2 / **ASIL-B** | **SG-03:** Shall not brake without a threat satisfying AEB entry conditions | `M7` (friction clamp), `perception_health` (cross-sensor sanity) | `target_selection.py` (fixed path-relative corridor; curvature double-count removed), `aeb.py` (`test_no_target_never_brakes`) | AEB stays within friction clamp (`-mu * g`); prevents `ENGAGED` entry while asserting (`!aeb_asserting` in `T4`) | No closed-loop false-positive rate benchmark or independent second-sensor plausibility cross-check on AEB |
| **H-05** | **Missing braking:** No or insufficient deceleration for a real in-path obstacle / VRU (30–90 km/h) | S3 / E4 / C3 / **ASIL-D** | **SG-04:** Shall command at least required deceleration to avoid collision with detected in-path obstacle within friction limit | `M1` (frame desync), `M5` (overrun), `M8` (collision), `perception_health` | `aeb.py` (FCW -> PARTIAL -> FULL -> HOLD, latched, escalate-only), `arbiter.py` (min-acceleration rule: AEB **never overridden**), `rss.py` / `shield.py` (`accel <= -b_min_lon`), direct LiDAR/radar AEB backup | Collision -> `MRM` (`T6b`); perception fault -> `MRM` (`T6`/`T9`) -> `SAFE_STOP` (`T10`); `shield_in_loop` intervenes independently of frozen perception | **Open gaps:** CARLA plant delivered `-6.5 m/s²` vs `-8 m/s²` demand (PROPOSED pedal map); 2/6 sudden-cyclist CARLA cases collided; REAL 36-route collision re-verification pending |
| **H-06** | **Unintended lane change into occupied lane:** Manoeuvre starts/continues into occupied target lane (60–90 km/h, opt-in planner) | S3 / E3 / C2 / **ASIL-B** | **SG-05:** Shall not change lane into an occupied lane | `M9` (map/loc integrity), `M1`–`M3` | `behavior.py` (RSS front/rear gap + UN R79 critical distance + min TTC + abort on gap loss), `rss.py` lateral proper response, `bsw.py` (opt-in) | Unsafe gap aborts lane change to origin lane; `loc_lost` -> `MRM` (`T6`/`T9`) | Behavior planner is OFF by default; `bsw.py` inhibit not yet wired into `behavior.py`; missed object detection causes missed inhibit |
| **H-07** | **Failure to warn the driver:** LDW, FCW, or degradation warning not delivered | S2 / E4 / C2 / **ASIL-B** | **SG-06:** Shall make pending warnings and degradation states available to the driver interface | `M1`–`M9`, `perception_health` | `aeb.py` (`0.8 s` FCW lead unless unavoidable), `ldw.py` (TLC + `0.3 m` backstop), `hmi/cluster.py` (banner + WAV tone) | Supervisor state (`DEGRADED`, `MRM`, `SAFE_STOP`, `FAULT`) exposed in `StackOutput` | No physical visual/audible/haptic vehicle actuator; simulation cluster output only |
| **H-08** | **Driver not monitored:** System fails to detect incapacitated/unresponsive driver while ENGAGED | S3 / E3 / C3 / **ASIL-C** | **SG-07:** Shall detect driver unavailability, or restrict ODD to supervised simulation | `hmi/escalation.py` (opt-in `hmi_enabled`, scripted `DriverSignals`) | `hmi/steering_torque.py` (torque takeover override), `hmi_rmf` request | `hmi_rmf` -> `MRM` (`T6`/`T9`) with hazard lamp -> `SAFE_STOP` (`T10`); `driver_takeover` -> `STANDBY` (`T15`) | **Open gap:** No physical DMS camera or hands-on sensor; `hmi_enabled` defaults to `False` |

---

## 4. AI Perception, Planning & Signal Hazards (`H-09`–`H-15`, SOTIF Scope)

Adopted from `adas/safety/docs/HARA_DRAFT.md` §6 and `adas/safety/docs/SOTIF_TRIGGERING_CONDITIONS.md`. These address **ISO 21448 (SOTIF)** functional insufficiencies in ML perception, planning, and traffic-light reading.

| Hazard ID | Malfunction / Insufficiency | Proposed S / E / C | Safety Goal | Monitors & Mechanisms | Supervisor Response | Known Limitation / Residual Risk |
|---|---|---|---|---|---|---|
| **H-09** | **AI misdetection:** Missed real obstacle (or non-COCO class) or ghost object | S3 / E3 / C2 | **SG-08:** Prevent undetected obstacles from causing collision via modality diversity & envelopes | `perception_health.py`, cross-sensor LiDAR/radar consistency, `occupancy.py` + `ground.py` (class-agnostic static obstacles), `rss.py` + `aeb.py` | Unmatched LiDAR/radar tracks feed AEB/RSS; sustained mismatch degrades speed cap / triggers `MRM` | YOLO recall `0.667` (`pacc-report.md`); PointPillars car recall `0.66`, ped `0.91` (`ROADMAP.md`) |
| **H-10** | **Monocular depth mis-scale:** Object placed too far -> late braking | S3 / E3 / C2 | **SG-08:** (Shared) Bound range estimation error via multi-sensor priority & health gate | `PH:depth` monitor (`depth_rel_max = 35%`), radar/LiDAR range preferred over monocular depth (`ADAS_SENSOR_ONLY_ARCHITECTURE.md` §3.5), `shield.py` | Injected depth fault -> `MRM` (`3.00 s`) -> `SAFE_STOP` (3/3 in `test_p6_faults.py`) | Monocular depth `AbsRel 0.213` vs `<= 0.15` target; mitigated in REAL by prioritizing radar/LiDAR |
| **H-11** | **Lattice planner infeasible:** QP returns no feasible trajectory | S3 / E2 / C2 | **SG-09:** Fall back deterministically when motion planner is infeasible | `M4` / `M6`, `lattice.py` explicit infeasibility reason | Falls back to baseline behavior; `aeb.py` and `rss.py` remain independent of lattice | Fallback inherits baseline longitudinal/lateral limits |
| **H-12** | **Perception-health false positive:** Healthy camera/lane judged faulty -> unnecessary stop | S2 / E3 / C2 | **SG-10:** Minimize spurious degradation/MRM stops via hysteresis | `perception_health.py` debounce + hysteresis + latched recovery (`test_nominal_stays_ok_1000_ticks`) | `T6`/`T9` -> `MRM`, `T15` driver takeover -> `STANDBY` | Thresholds untuned for CARLA: `PH:lane_conf` caused `22–24%` `SAFE_STOP` ticks in `p47-report.md` |
| **H-13** | **Perception-health false negative:** Real camera outage/dark/freeze/overrun missed | S3 / E3 / C2 | **SG-02 / SG-04:** Detect sensor/compute failure and stop safely | `M1` (desync), `M5` (overrun), frame stall watchdog, `perception_health.py` (`camera_drop`, `camera_dark`, `latency_2x_budget`), `shield.py` | Injected faults -> `MRM` -> `SAFE_STOP` (3/3 in `test_p6_faults.py`; non-vacuous shield on `FS-braking-lead-50`) | Thresholds validated in surrogate fault suite; CARLA REAL fault matrix still partial |
| **H-14** | **Traffic-light false green > filter window:** True RED read as GREEN `> 3.0 s` -> red-light run | S3 / E2 / C3 | **SG-11:** Reject transient false-green glitches and treat unknown signals conservatively | `light_plausibility.py` (`n_green = 60` frames / `3.0 s`), `UNKNOWN` within `60 m` -> treated as `RED` | Stops before stop line on `2.5 s` injected glitch (3/3 in `test_p6_faults.py`) | **Fundamental single-camera limit:** Persistent false green `> 3.0 s` (`5 s` test) cannot be detected without V2X, map phase, or second sensor |
| **H-15** | **Traffic-light hesitation at real red->green:** `3.0 s` plausibility delay increases rear-end exposure | S2 / E4 / C2 | **SG-11:** (Trade-off) Balance glitch rejection against green-resume latency | `light_plausibility.py` (`n_keep = 100` frames memory on brief dropout) | Vehicle holds safely at stop line for `+2.95 s` before resuming | Accepted trade-off (`n_green = 3.0 s` PROPOSED); rear-end exposure in CARLA traffic not yet quantified |

---

## 5. Runtime Monitors (`M1`–`M9`) and Supervisor Statechart Mapping

### Runtime Monitors Inventory

| Monitor | Implementation | Trigger Condition | Fault Class / Guard | Primary Supervisor Transition |
|---|---|---|---|---|
| **M1** Frame Sync | `adas/safety/monitors.py` | `frame_image != frame_snapshot` for `> 2` ticks (`n_desync`) or `> 20` ticks (`n_desync_fatal`) | `f_rec` (transient) / `f_fatal` (persistent) | `T5` (`ENGAGED -> DEGRADED`) / `T1` (`* -> FAULT`) |
| **M2** Lane Age | `adas/safety/monitors.py` | `t - lane.t_meas > 0.15 s` (`t_lane`) or `> T_lane_max` | `lane_age_gt` (`f_rec`) / `lane_age_gt_max` | `T5` (`ENGAGED -> DEGRADED`) / `T6`,`T9` (`-> MRM`) |
| **M3** Lane Validity & Plausibility | `adas/safety/monitors.py` | Missing/invalid lane, non-finite values, `\|kappa\| > 0.1 1/m`, `\|e_y\| > width`, `\|e_psi\| > 0.6 rad`, or `conf < 0.4` | `f_rec`, `c_lt_lo` | `T5` (`ENGAGED -> DEGRADED`) -> `T9` (`-> MRM` on `t_deg_exceeded`) |
| **M4** Solver Health | `adas/safety/monitors.py` | Consecutive MPC `solver_ok == False` (`n_fail_ge1`, `n_fail_ge_max`) | `n_fail_ge1` / `n_fail_ge_max` | `T5` (`ENGAGED -> DEGRADED`, LQR/PP fallback) -> `T9` (`-> MRM`) |
| **M5** Loop Overrun | `adas/safety/monitors.py` | `compute_time > dt` for `>= 3` consecutive ticks (`n_overrun`) | `f_rec` | `T5` (`ENGAGED -> DEGRADED`) -> `T9` (`-> MRM` if sustained) |
| **M6** Stage Exception | `adas/safety/monitors.py` | Unhandled stage exception (`exception` / `exception_fatal`) | `f_rec` or `f_fatal` | `T5` (`-> DEGRADED`) or `T1` (`-> FAULT`) |
| **M7** Command Plausibility | `adas/safety/monitors.py` | Non-finite `delta`/`accel` (`fatal`) or `\|delta\| > delta_max`, `accel < -mu*g`, `accel > a_max` (`rec`) | `f_fatal` / `f_rec` | `T1` (`* -> FAULT`) / `T5` (`-> DEGRADED`) |
| **M8** Collision & Frame Stall | `adas/safety/monitors.py` | Physics contact (`collision`) or `t - t_last_frame > 0.15 s` (`frame_stall`) | `collision`, `frame_stall` | `T6b` (`ENGAGED/DEGRADED -> MRM`), `T6`/`T9` (`-> MRM`) |
| **M9** Localization Integrity | `adas/safety/loc_monitor.py` | Windowed k-of-n NIS (`11/11`), covariance (`sigma_ey > 0.10 m`, `sigma_s > 1.0 m`), update age `> 0.3 s`, curvature mismatch (`5/8`), landmark reject `> 50%`, signed bias/CUSUM held `> 0.7 s` | `loc_lost` (gates map consumers) | `T6` (`ENGAGED -> MRM`), `T9` (`DEGRADED -> MRM`) |
| **PH / LP** Perception & Light Health | `adas/safety/perception_health.py`, `adas/safety/light_plausibility.py` | Camera dark/drop, low lane conf, depth rel error `> 35%`, latency `> budget`, transient false-green | Escalates to `DEGRADED`/`MRM`; holds `RED` for `3.0 s` | `T5`, `T6`, `T9` -> `MRM` -> `T10` (`SAFE_STOP`) |

### Supervisor Statechart (`adas/supervisor/statechart.py`)

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> STANDBY : T2 (init_ready)
    INIT --> FAULT : T3 (init_failed)
    STANDBY --> ENGAGED : T4 (engage_request & h_ok & c_ge_engage & v_le_engage & !aeb_asserting)
    ENGAGED --> DEGRADED : T5 (f_rec | c_lt_lo | n_fail_ge1 | lane_age_gt)
    DEGRADED --> ENGAGED : T8 (recovered_held)
    ENGAGED --> MRM : T6 / T6b (collision | lane_age_gt_max | recovery_failed | frame_stall | loc_lost | hmi_rmf)
    DEGRADED --> MRM : T9 / T6b (collision | t_deg_exceeded | lane_age_gt_max | n_fail_ge_max | frame_stall | loc_lost | hmi_rmf)
    ENGAGED --> STANDBY : T7 (driver_disengage)
    DEGRADED --> STANDBY : T14 (driver_disengage)
    MRM --> SAFE_STOP : T10 (stopped_held: v < 0.1 m/s)
    MRM --> STANDBY : T15 (driver_takeover)
    SAFE_STOP --> STANDBY : T11 (reset_to_standby & h_ok)
    INIT --> FAULT : T1 (f_fatal from any non-FAULT/SHUTDOWN state)
    FAULT --> SHUTDOWN : T12 (reset_and_restart)
    SAFE_STOP --> SHUTDOWN : T13 (end_or_quit from any state)
```

---

## 6. Change Governance (SDLC §11 & §12)

Any change touching `adas/safety/`, `adas/supervisor/`, `adas/arbitration/`, `adas/features/aeb.py`, RSS parameters, monitors M1–M9, or actuation limits is classified as **`Safety`** and requires:
1. **Gate G2:** HARA delta update in this document and `adas/safety/docs/HARA_DRAFT.md`, co-signed by the **Safety Owner**.
2. **Gate G4:** Passing unit, parity, statechart validation (`test_statechart.py`), and fault-injection suite (`adas/sim/fault_suite.py` via `adas/tests/test_p6_faults.py`).
3. **Gate G5:** Full 36-route SIM + REAL CARLA validation (`>= 2` seeds) with zero regression, signed by QA Reviewer and Safety Owner.
