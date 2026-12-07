# Requirements Engineering Guide (`docs/requirements/`)

> **Status:** ADOPTED (2026-12-07) — Governed by [`docs/process/SDLC.md`](../process/SDLC.md) §3  
> **Maturity Tag:** `[SIM-CARLA, not validated]` — Simulation-only guidance; **nothing in this repository is road-ready or certified**.

This directory contains the version-controlled, V-model requirements specifications for the `adas` stack (`adas/`, `cpp/`, `rust/`, `configs/`, `models/`, `interfaces/`). Legacy code under `legacy/` (formerly `src/`) is frozen and out of scope for new requirements.

---

## 1. Why This Requirements Discipline Exists

Autonomous and assisted driving software fails most often at **interface boundaries and implicit assumptions** — for example, a perception module silently consuming simulator ground truth, or a braking law assuming `-8 m/s²` deceleration when the vehicle plant only delivers `-6.5 m/s²`. To prevent requirement drift in a fast-moving ML + control repository, this project applies four software & systems engineering principles:

1. **Atomic, Verifiable Requirements (ISO/IEC/IEEE 29148):** Every requirement states *one* measurable obligation with explicit numeric acceptance criteria so Gate **G1** ("testable criteria exist") is objective rather than opinion-based.
2. **Bidirectional V-Model Traceability (ISO 26262-8 / ASPICE SWE.1–SWE.6):** Every requirement links forward to design/ADRs, code, unit/parity tests, and CARLA evaluation metrics, and every safety-relevant PR links backward to a `REQ` ID. This prevents orphan code and unverified safety claims.
3. **Explicit ODD Scoping (ISO 21448 SOTIF):** A requirement without an Operational Design Domain (ODD) is unbounded. Stating exact speed ranges, road geometries, sensor configurations (`SIM` vs `REAL`), and simulator assumptions exposes triggering conditions early.
4. **Risk-Proportional Criticality Tagging (ASIL-like Guidance):** Tagging requirements with `QM` or `ASIL-A`–`ASIL-D` (strictly as engineering guidance, *not* certification) focuses formal review, fault injection, and Safety Owner sign-off (Gates **G2** and **G5**) where failure severity is highest.

---

## 2. Requirement ID Taxonomy

All requirements use the canonical format defined in `docs/process/SDLC.md` §3:

```text
REQ-<AREA>-<NNN>
```

Where `<NNN>` is a zero-padded 3-digit sequence number (`001`, `002`, ...) that is **never reused** if a requirement is deprecated or retired.

| `<AREA>` | Subsystem / Domain | Typical Modules |
|---|---|---|
| `SYS` | System-level product behavior, truth boundary, opt-in policy | `adas/sim/pipeline.py`, `adas/carla_bridge/sensor_only.py`, `configs/` |
| `SAF` | Functional safety, RSS, AEB, monitors M1–M8, shields | `adas/safety/`, `adas/features/aeb.py`, `adas/arbitration/` |
| `SUP` | Supervisor statechart, degradation, MRM, SAFE_STOP | `adas/supervisor/` |
| `LOC` | Ego localization, EKF, LiDAR scan-to-map, M9 integrity | `adas/localization/`, `adas/safety/loc_monitor.py` |
| `PER` | Camera/LiDAR/radar perception, lane, objects, traffic lights | `adas/perception/` |
| `PRD` | Motion prediction (physics + learned MTR-lite) | `adas/prediction/` |
| `PLN` | Route, behavior, lane change, lattice, PJSO, traffic rules | `adas/planning/` |
| `CTL` | Lateral MPC/LQR/PP, longitudinal ACC, speed planner | `adas/control/`, `adas/features/acc.py`, `adas/features/speed_planner.py` |
| `HMI` | Driver warnings (FCW, LDW, cluster), DMS escalation | `adas/hmi/` |
| `CAN` | CAN-FD framing, DBC, CRC/authentication | `adas/canbus/`, `rust/adas-canbus/` |
| `PERF` | Real-time loop latency, jitter, compute/VRAM budgets | `tools/profile_loop.py`, `cpp/`, `rust/` |

---

## 3. Mandatory Requirement Schema

Every requirement entry in `docs/requirements/*.md` MUST include the following fields:

| Field | Description |
|---|---|
| **ID & Title** | Unique `REQ-<AREA>-<NNN>` and concise imperative title |
| **Statement** | Clear `SHALL` statement specifying observable behavior (SI units, rad, stack path frame: `s` forward, `l`/`e_y` right positive) |
| **Rationale** | *Why* this requirement exists for FrontViewPredictiveControl (risk, architectural invariant, or roadmap exit criterion) |
| **Acceptance Criteria** | Objective, numeric pass/fail thresholds (never lowered to make a failing run pass — SDLC §8) |
| **Verification Method** | One or more of the canonical methods in §4 |
| **ODD Scope** | Applicable config (`SIM`, `REAL`, or `Surrogate`), speed range, road/weather/route set |
| **Safety Relevance** | `QM` or proposed `ASIL-A` / `ASIL-B` / `ASIL-C` / `ASIL-D` guidance tag (not certified) |
| **Status Tag** | `[SIM-SURROGATE]`, `[SIM-CARLA, not validated]`, or `[VALIDATED]` |
| **Traceability** | Links to design doc/ADR, source modules, test IDs, CARLA metric, and legacy IDs in `adas/safety/docs/REQUIREMENTS_TRACE.md` |

---

## 4. Verification Methods

Per `docs/process/SDLC.md` §3 and §7, requirements are verified using one or more of the following methods:

| Method | Scope & Tooling | Gate |
|---|---|---|
| `unit` | Deterministic math, statechart exhaustiveness, boundary/property tests (`pytest adas/tests`, GoogleTest, `cargo test`) | G4 (every PR) |
| `parity` | Flags-off bit-identical baseline identity (`tools/parity/ident.py`, `cmp_ident.py`) and native C++/Rust vs Python tolerance parity | G4 (every `adas/` PR) |
| `integration` | Closed-loop surrogate stack scenarios and fault injection (`adas/tests/test_*integration*.py`, `adas/sim/fault_suite.py`) | G4 (every PR / safety PR) |
| `CARLA` | Closed-loop CARLA 1.0 evaluation (`SIM` and `REAL`) on 4 smoke routes, 36 non-holdout routes (`adas/eval/routes_v1.json`, `>= 2` seeds), and 4 holdout routes at release only | G5 (behaviour / default / safety / release) |
| `analysis` | Static inspection, HARA/SOTIF review, architecture/import boundary checks, latency profiling (`tools/profile_loop.py`), code review | G2 / G3 / G4 |

---

## 5. ODD Scope & Safety-Relevance Conventions

### Operational Design Domain (ODD)
All V1 requirements target **CARLA 1.0 simulation** (`-RenderOffScreen -nosound -quality-level=Low`) and the **surrogate physics harness** (`adas/sim/`):
- **Route set:** 36 non-holdout development routes (`adas/eval/routes_v1.json`) across CARLA towns; 4 `holdout: true` routes reserved strictly for release validation (never tuned on).
- **Speed & geometry:** Urban and arterial/highway speeds up to 90 km/h (engagement guard `<= 16.7 m/s` / 60 km/h in default supervisor), straight roads, curves (`|kappa| <= 0.1 1/m`), intersections with traffic signals, NPC vehicles, and crossing VRUs.
- **Sensor modes:** `SIM` (simulator-derived state baseline) and `REAL` (`--sensor-only`: RGB cameras, 64-ch LiDAR, front radar, IMU, GNSS, wheel-speed odometry + offline OpenDRIVE HD map).
- **Explicit exclusions:** Physical road vehicles, real sensors/actuators, low-friction surfaces (`mu` is fixed in sim), adverse weather beyond CARLA presets, and real physical Driver Monitoring Systems (DMS).

### ASIL-Like Tags (Guidance Only)
Inspired by ISO 26262-3 severity/exposure/controllability classification (see `docs/safety/HARA.md` and `adas/safety/docs/HARA_DRAFT.md`):
- **`QM` (Quality Management):** Non-safety quality, ergonomics, tooling, or pure development throughput.
- **`ASIL-A` / `ASIL-B` (Guidance):** Moderate-to-high risk hazards with effective fallback or controllability (e.g., degraded lateral fallback, false-positive braking, lane-change inhibit).
- **`ASIL-C` / `ASIL-D` (Guidance):** Highest-severity hazards where failure directly leads to collision or loss of lateral/longitudinal control (e.g., unintended steering, missing AEB/RSS braking, truth-boundary corruption hiding perception failure). Requires **Safety Owner G2 + G5 sign-off** and **fault-injection testing** (`adas/sim/fault_suite.py`).

> **Non-Compliance Notice (DOC-01):** These tags are *internal engineering priority labels* informed by ISO 26262. No ASIL has been formally assessed, decomposed, or certified.

---

## 6. Traceability to `adas/safety/docs/REQUIREMENTS_TRACE.md`

`adas/safety/docs/REQUIREMENTS_TRACE.md` is the existing fine-grained engineering trace table (using functional IDs such as `LK-01..06`, `LDW-01..03`, `LKA-01`, `ACC-01..05`, `AEB-01..05`, `BSW-01`, `TSR-01`, `SPD-01`, `PLN-01..06`, `STM-01..03`, `MON-01`, `LOC-01`, `HMI-01..03`, `LEG-01..02`, `DOC-01`, `CMP-01`, and `EX-P1..P8`).

Rather than duplicating or breaking `adas/tests/test_safety_docs.py` (which parses `REQUIREMENTS_TRACE.md`), the two layers work hierarchically:

```text
docs/requirements/REQ_ADAS_V1.md          (Top-level & subsystem V1 requirements: REQ-<AREA>-<NNN>)
        │
        ├──► docs/adr/NNNN-*.md           (Architecture decisions & rationale — Gate G2)
        ├──► docs/safety/HARA.md          (Hazards H-01..H-15 & Safety Goals SG-01..SG-07)
        └──► adas/safety/docs/REQUIREMENTS_TRACE.md
                  │                       (Fine-grained functional rows: LK-*, AEB-*, STM-*, LOC-*, ...)
                  ├──► adas/** code       (Implementation anchors)
                  ├──► adas/tests/**      (Automated unit / integration / fault tests — Gate G4)
                  └──► docs/reports/**    (CARLA SIM/REAL evaluation evidence — Gate G5)
```

**Update Rule (SDLC §3 & §16):** Every PR that introduces, modifies, or retires behavior linked to a `REQ-<AREA>-<NNN>` MUST cite the `REQ` ID in its PR description and update both the requirement status and the corresponding trace row in `adas/safety/docs/REQUIREMENTS_TRACE.md`.

---

## 7. Document Index

| Document | Scope |
|---|---|
| [`REQ_ADAS_V1.md`](REQ_ADAS_V1.md) | Top-level and subsystem V1 requirements for `adas` SIM & REAL |
| [`../process/SDLC.md`](../process/SDLC.md) | Authoritative SDLC phases, gates G0–G6, and change classes |
| [`../safety/HARA.md`](../safety/HARA.md) | Adopted HARA summary linking hazards to safety goals and monitors |
| [`../../adas/safety/docs/REQUIREMENTS_TRACE.md`](../../adas/safety/docs/REQUIREMENTS_TRACE.md) | Fine-grained code-and-test traceability matrix |
