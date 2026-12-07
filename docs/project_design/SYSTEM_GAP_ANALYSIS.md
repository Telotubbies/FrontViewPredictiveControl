# System Gap Analysis

Phase 0 · 2026-11-25. This document compares REQUIREMENTS_SPECIFICATION.md with the current state recorded in EXISTING_SYSTEM_AUDIT.md.

**Gap size**
- **None**: the requirement is met.
- **Small**: about one change or one file.
- **Medium**: a module-level change.
- **Large**: a new component, a redesign, or a data or training effort.

**Status**
- **Absent**: not implemented.
- **Partial**: implemented in part.
- **Wrong**: implemented, but behaves incorrectly.
- **Dead**: implemented, but not on the live path.

## 1. Gap table

| Req | Current state | Status | Gap | Blocking audit IDs |
|---|---|---|---|---|
| SIM-01 sync mode | Async, `camera.listen` | Absent | Medium | H-R1 |
| SIM-02 sim time | `time.time()` everywhere | Wrong | Medium | H-R1 |
| SIM-03 frame alignment | The queue drops the frame id | Absent | Small | H-R2 |
| SIM-04 reproducibility | Impossible in async mode | Absent | Medium (depends on SIM-01/02/05) | H-R1 |
| SIM-06 config-driven rig | Mount hard-coded in 3 places; `--town` unused; Tesla blueprint absent | Partial | Small | M (CLI), C-P3 |
| SIM-07 version check | None. Docs point at the 0.10.0 wheel. | Absent | Small | L |
| PER-01 no privileged state in perception | The GT mask is the default; fusion is ≥ 80 % map; obstacles come from `get_actors` | Wrong | **Large** | C-P2, C-P3 |
| PER-02/03 one camera model, round trip | Pitch sign bug; broken transform composition; extrinsics duplicated | Wrong | Medium | C-P1, C-P3 |
| PER-04 lane-estimate contract | Fields exist in `FrameState`; no valid range; clipped ±0.55 m | Partial | Small | H-C3 |
| PER-05 confidence | Measures pixel coverage | Wrong | Medium | H-P1 |
| PER-06 accuracy vs oracle | Never measured | Absent | Medium (needs an evaluation harness) | — |
| PER-07 latency | Not measured | Absent | Small | — |
| PER-08 dataset hygiene | Random frame split; no checkpoint or dataset in the repo; head mismatch; AutomotiveHDR domain shift | Wrong | **Large** (re-collect, re-label, retrain) | H-P2 |
| CTL-01 vehicle identification | L and δ_max hard-coded; `steering_curve` ignored | Absent | Medium | C-C2 |
| CTL-02 single unit conversion | rad/0.7, then a 0.40 rad clamp applied to normalised steer, then clip ±1.1 | Wrong | Small | H-C2 |
| CTL-03 Frenet error model | Mixed straight-line / curved cost | Wrong | Medium | H-C1 |
| CTL-04 hard constraints | No steer-rate constraint; speed bound of 20 m/s | Partial | Small | M |
| CTL-05 solver status | Not checked | Absent | Small | C-C1 |
| CTL-06 timing | Not measured; no time limit | Absent | Small | C-C1 |
| CTL-07 bumpless transfer | PP EMA reset on every MPC success | Absent | Small | M |
| CTL-08 no unmodelled filters | EMA 0.8 (τ ≈ 0.22 s) plus stacked smoothers | Wrong | Small (remove) / Medium (retune) | H-C4 |
| CTL-09/10 closed-loop accuracy | Never measured | Absent | Medium (harness) | — |
| CTL-11 longitudinal | Open-loop pedal map; kick-start hack | Partial | Medium | M |
| STM-01..06 supervisory FSM | None. Feature enums are independent. | Absent | **Large** (new component) | H-R5 |
| ARB-01/02 single authority | `apply_control` called twice; stuck recovery outside the arbiter | Wrong | Small (code) / Medium (tests) | C-R1 |
| SAF-01 no silent failures | DEBUG-level swallowing; orchestrator continues | Wrong | Small | C-R2 |
| SAF-02 watchdog | Dead code only | Absent | Medium | C-R3 |
| SAF-03 AEB policy | TTC only, no latch, brake cap 0.8 | Partial | Medium | H-R4 |
| SAF-04 safety envelope | Unit mismatch; CTE intervention unreachable | Wrong | Small | H-C2, H-C3 |
| SAF-05 MRM | None. A pipeline exception exits without braking. | Absent | Medium | H-R3 |
| SAF-06 honest claims | docs/design claims ISO 26262 / ASIL | Wrong | Small (docs) | §4 audit |
| ADS-01..04 | Modules exist and use the oracle; not supervisor-gated | Partial | Medium | C-P2, H-R5 |
| TEL-01 per-tick log | Partial: `sim_time` is garbage, `mpc_accel` = 0, `map_name` "unknown" | Partial | Small | M |
| TEL-02 non-blocking | AsyncTelemetrySink exists | Met (unverified) | None/Small | — |
| SWE-01 one loop | Monolithic loop; orchestrator unused; other loops in gui, scripts and managers | Wrong | Medium | M |
| SWE-02 config single source | MPC weights hard-coded; many orphan keys | Wrong | Small | H-C5 |
| SWE-03 CI | Bad import; 5 files; no closed loop | Wrong | Small/Medium | M |
| SWE-04 file size | `lane_trajectory.py` is 2105 lines | Wrong | Medium | L |
| VAL-01..03 campaign | None | Absent | **Large** | — |

## 2. Summary

- **Large gaps (4):**
  - separating perception from privileged data, and retraining (PER-01, PER-08);
  - a supervisory state machine (STM);
  - a validation campaign with a harness (VAL);
  - re-collecting the dataset for CARLA 1.0 imagery.
- **Correctness defects to fix before any measurement means anything:** C-R1, C-P1, C-P3, C-C1, C-C2, H-C1, H-C2, H-C3, H-C4. These are mostly small, local changes.
- **Infrastructure prerequisites:** synchronous mode, simulation time, frame alignment, and one main loop (SIM-01..04, SWE-01). Nothing in the validation campaign is meaningful without them.

## 3. Proposed order of closing gaps

The order is dependency-driven and reflects the plan set out in FINAL_PROJECT_DESIGN_REVIEW.md.

1. **M0 Foundations:** SIM-01..07, SWE-01, ARB-01, SAF-01, and a CI fix.
2. **M1 Correctness:** CTL-01/02/05/08, PER-02/03 (camera model plus round-trip test), CTL-03 (Frenet MPC), CTL-04/06/07.
3. **M2 Supervision:** STM-01..06, SAF-02..05, ARB-02.
4. **M3 Evaluation harness:** an oracle module, scenario runner, and metrics (CTL-09, VAL-02). The baseline uses oracle perception.
5. **M4 Perception:** PER-01 (camera-only mode), PER-04..08, and DSUNet re-collection and retraining on the pinned CARLA 1.0 post-process profile. Then CTL-10.
6. **M5 ADAS integration and campaign:** ADS-01..04, then VAL-01..03.
