# State and Control Design

Phase 3 · 2026-11-25 · Status: **PROPOSED DESIGN**. It is not implemented, and the properties in §6 are not yet verified.

Covers requirements STM-01..06, ARB-01/02, SAF-02..05 and CTL-07. The audit IDs it fixes are H-R5, C-R1, C-R3 and H-R3.

## 1. Paradigm comparison

The question is how to structure supervision in a single-process, 20 Hz, synchronous control loop.

| Paradigm | Strengths | Weaknesses | Verifiability | Fit here |
|---|---|---|---|---|
| Flat FSM | Simple, exhaustive transition tables, easy to test | State explosion when features combine (7 features × modes) | High (finite table, model-checkable) | Good for the **supervisor** only |
| Hierarchical SM / statecharts (Harel 1987 [R-Harel1987]) | Nesting removes explosion; orthogonal regions model independent features; entry/exit actions | Semantics vary by tool; history states are subtle | High with a fixed semantics (SCXML [R-SCXML]) | **Chosen**: supervisor plus orthogonal feature regions |
| Behaviour trees [R-Colledanchise2018] | Modular and reactive; popular in robotics and games | Implicit state; safety "latching" needs extra memory nodes; harder to prove mutual exclusion | Medium | Rejected for the supervisor; acceptable later for scenario scripting (ScenarioRunner already uses py-trees) |
| Event-driven / pub-sub | Decoupled | Ordering and timing nondeterminism; that is the current failure mode | Low unless sync | Rejected as a control structure. Events are still used as *inputs* (fault events). |
| Supervisory control theory (Ramadge–Wonham [R-RamadgeWonham1987]) | A formal synthesis of a maximally permissive supervisor | Heavy tooling; overkill for about 7 states | Very high | Used *informally*: plant behaviour is constrained by guards, and §6 states the properties |
| Simplex / runtime assurance [R-Sha2001] | A verified safety controller backs up a complex controller, with a switching rule | Needs a recoverable-region argument | High for the switch | **Adopted as a pattern**: MPC is the "complex" controller, and the envelope plus MRM is the "safety" controller (§5) |

**Decision (TDR-02).**
- Use one hierarchical state machine with fixed, synchronous run-to-completion semantics, stepped exactly once per sim tick.
- It has one supervisory region and orthogonal feature regions.
- Implement it as plain Python with transition tables (data, not code), so it can be exported to a model checker. No framework dependency.

**Rationale.** The decision follows from three things:
- the requirement for mutual exclusion (STM-03);
- the deterministic tick from SIM-01;
- the need to run table-driven tests.

## 2. Execution semantics (normative)

1. **One step per tick.** At tick k the supervisor receives an input vector I_k: health flags, data ages, the driver request and the feature requests. All inputs are sampled once at the start of the tick.
2. **One transition per region.** It evaluates outgoing transitions of the active state **in priority order** and takes at most one transition per region per tick. There is no transient chaining, except an immediate FAULT, which may be taken from any state.
3. **Order of actions.** Exit actions run, then transition actions, then entry actions.
4. **Arbitration.** The outputs (mode and feature enables) are consumed by the arbiter in the same tick.
5. **Logging.** Each transition is logged with its tick, frame, from and to states, the guard, and a reason code (STM-03, TEL-01).

**Consequence.** The fault reaction latency is at most one tick, plus the detection latency of the monitor (§4). With Δt = 0.05 s and a monitor that detects within 3 ticks, T_react ≤ 0.2 s meets STM-04 **[DER]**.

## 3. Supervisory states

### 3.1 State taxonomy

| ID | State | Meaning | Entry action | Exit action | Invariant (must hold while active) |
|---|---|---|---|---|---|
| S0 | INIT | Connect, configure sync mode, spawn the actor, identify the vehicle (CTL-01), version check (SIM-07) | Apply sync settings; start monitors | — | No actuation commands sent (hand brake on) |
| S1 | STANDBY | Ready, not engaged; the driver or scenario holds control | Reset controllers and filters | — | The arbiter outputs pass-through or hold; features inhibited except warnings (FCW, LDW) |
| S2 | ENGAGED | Nominal automated lane keeping plus enabled longitudinal features | Initialise the MPC warm start from the current state (bumpless) | — | Health = OK; lane-estimate age ≤ T_lane; MPC is the active lateral source |
| S3 | DEGRADED | A recoverable fault: low lane confidence, a solver failure (≤ k consecutive), a perception timeout below T_lane_max | Switch lateral to FALLBACK_PP with bumpless transfer (CTL-07); cap the speed at v_deg; raise the HMI warning | Clear the warning | v ≤ v_deg; timer t_deg running; the supervisor is never left in DEGRADED longer than T_deg,max |
| S4 | MRM | Minimal-risk manoeuvre: decelerate at a_mrm in lane to a stop | Latch; hazard lights; freeze the speed reference to the ramp | — | a_cmd ≤ a_mrm; the lateral source is the best available (MPC → PP → hold the last curvature) |
| S5 | SAFE_STOP | The vehicle is stopped and secured | Hand brake on; throttle 0 | — | v ≈ 0; no motion commands |
| S6 | FAULT | Unrecoverable: a simulator disconnect, an internal exception in the supervisor or arbiter, or a frame desync | Emergency brake via the last-resort path (§5.3); log the dump | — | Only operator reset leaves FAULT |
| S7 | SHUTDOWN | Restore world settings, destroy actors, flush telemetry | Restore settings; flush; destroy | — | Terminal |

Feature regions are **orthogonal** to the supervisor and gated by it (STM-06):

| Region | Sub-states | Gate |
|---|---|---|
| AEB | IDLE → FCW → PARTIAL → FULL → HOLD | Active in STANDBY, ENGAGED, DEGRADED and MRM. **Never** inhibited by a lower layer. |
| ACC | OFF → STANDBY → CRUISE / FOLLOW / STOP_GO, plus CAP | Region active in {ENGAGED, DEGRADED}. CRUISE/FOLLOW/STOP_GO only in ENGAGED; in DEGRADED only CAP, i.e. a_ACC acts as an upper bound only (M3) |
| LDW | OFF → ARMED → WARN | All states except INIT, FAULT and SHUTDOWN |
| LCA / BSW | OFF → MONITOR → (LCA_ACTIVE) | LCA_ACTIVE only in ENGAGED with confidence ≥ c_hi. BSW monitoring is always on. |
| TSR | OFF → ACTIVE | Informational; feeds the speed limit to v_ref |
| RECOVERY (stuck) | IDLE → DETECTED → REVERSING → DONE / FAILED | ENGAGED only. FAILED leads to MRM. Runs **through the arbiter**, which fixes C-R1. |

### 3.2 Transition table (supervisor)

Guards are evaluated in the listed priority order (1 = highest). The symbols are:

| Symbol | Meaning |
|---|---|
| `F_fatal` | Unrecoverable fault flag |
| `F_rec` | Recoverable fault flag |
| `H_ok` | All monitors OK for ≥ T_hyst |
| `c` | Lane confidence |
| `n_fail` | Consecutive solver failures |
| `age_lane` | Age of the last valid lane estimate |

**v2 (2026-11-25), revised after the independent review, findings C1, H1–H3, H5, M6 and M8 (§8).** Priorities are **unique within each source state**, and a table validator test enforces this. Lower numbers are evaluated first. The first enabled guard fires, and at most one supervisor transition happens per tick.

Derived predicates:
- `AEB_asserting ≜ AEB ∈ {PARTIAL, FULL, HOLD}`. This one predicate is used everywhere (H1).
- `F_fatal` is **latched**. It is cleared only by `reset_and_restart`.
- `frame_stall` means the simulation frame has not advanced for > T_stall. It is measured on the sim side, outside the FSM (M8), and replaces the unfireable "controller-output age" watchdog.

| # | From | To | Guard | Pri |
|---|---|---|---|---|
| T13 | S0–S6 (every state except SHUTDOWN) | SHUTDOWN | end_of_scenario ∨ quit | 0 |
| T1 | S0–S5 (**not** FAULT, not SHUTDOWN) | FAULT | F_fatal (sim disconnect, frame desync > N_desync, exception in the supervisor or arbiter, actor destroyed) | 1 |
| T12 | FAULT | SHUTDOWN | reset_and_restart. Leaving FAULT costs a full respawn. | 1 |
| T3 | INIT | FAULT | an INIT step fails ∨ t_in_state > T_init | 2 |
| T2 | INIT | STANDBY | settings applied ∧ version OK ∧ vehicle identified ∧ first frame received | 3 |
| T4 | STANDBY | ENGAGED | engage_request ∧ H_ok ∧ c ≥ c_engage ∧ v ≤ v_engage,max ∧ ¬AEB_asserting | 2 |
| T6b | {ENGAGED, DEGRADED} | MRM | collision_event, with no velocity gate (H3) | 2 |
| T6 | ENGAGED | MRM | age_lane > T_lane_max ∨ recovery_failed ∨ frame_stall | 3 |
| T5 | ENGAGED | DEGRADED | F_rec ∨ c < c_lo ∨ n_fail ≥ 1 ∨ age_lane > T_lane | 4 |
| T7 | ENGAGED | STANDBY | driver_disengage. There is **no** AEB conjunct: AEB is orthogonal and keeps braking across the change (H2). | 5 |
| T9 | DEGRADED | MRM | t_deg ≥ T_deg,max ∨ age_lane > T_lane_max ∨ n_fail ≥ N_fail_max ∨ frame_stall | 3 |
| T14 | DEGRADED | STANDBY | driver_disengage (H2) | 4 |
| T8 | DEGRADED | ENGAGED | H_ok ∧ c ≥ c_hi (hysteresis: c_hi > c_lo) ∧ n_fail = 0, all held for T_hyst | 5 |
| T15 | MRM | STANDBY | driver_takeover (explicit steer or brake override). The driver is always the fallback in an L2 system. | 2 |
| T10 | MRM | SAFE_STOP | v < v_stop for ≥ T_stop | 3 |
| T11 | SAFE_STOP | STANDBY | reset_to_standby ∧ H_ok | 2 |

A collision in STANDBY, where the driver is in control, does not change the state. It is a **logged no-op**. FAULT has no T1 self-loop, so its entry action (emergency brake, dump) runs exactly once (C1).

Note: **MRM cannot return to ENGAGED.** This is deliberate (the latch), and it keeps the safety argument simple.

### 3.3 Proposed parameter values [REC]

| Symbol | Value | Basis |
|---|---|---|
| Δt | 0.05 s | SIM-01 |
| T_lane | 0.15 s (3 ticks) | Inside the MPC horizon; the vehicle travels 2.5 m at 60 km/h |
| T_lane_max | 1.0 s | Lane estimate dead-reckoned; error growth Δe_y = v sin(e_ψ) T + ½ v² κ_err T² gives **0.29 m** at 1° heading error and 60 km/h (corrected from 0.15 m by review M4). This uses about 60 % of a 0.5 m lateral budget. |
| T_deg,max | 10 s | Bounded degraded operation (liveness) |
| c_engage / c_hi / c_lo | 0.7 / 0.6 / 0.4 | Hysteresis band; calibrate against the oracle (PER-05) |
| N_fail_max | 3 consecutive | 0.15 s |
| v_deg | min(v_set, 40 km/h) | Smaller lateral error at fallback |
| a_mrm | −3 m/s² | Comfortable but firm; from 60 km/h it stops in ~5.6 s and 46 m |
| v_stop, T_stop | 0.1 m/s, 0.5 s | — |
| T_init | 5 s | INIT timeout (M7) |
| v_engage,max | 16.7 m/s (60 km/h) | ODD upper speed |
| T_stall | 3Δt = 0.15 s | Sim-side frame-stall watchdog (M8) |
| T_mrm | v_max/\|a_mrm\| + T_stop + Δt = 6.11 s at 60 km/h | Bound for L2 (M7) |
| T_reverse,max, T_rec | 3 s, 6 s | RECOVERY bounds (L4) |
| T_hyst | 1.0 s | — |

All values come from configuration (SWE-02). These are starting points to be tuned in M2.

## 4. Monitors (inputs to the guards)

| Monitor | Signal | Threshold | Reaction | Detects audit |
|---|---|---|---|---|
| M1 Frame sync | `image.frame == snapshot.frame` | Mismatch > N_desync = 2 ticks | F_rec, then F_fatal if persistent | H-R2 |
| M2 Sensor age | t_sim − t_image | > T_lane | F_rec | — |
| M3 Lane validity | Confidence, valid range | c < c_lo or x_max < 15 m | F_rec | H-P1 |
| M4 Solver | Status ∉ {Solve_Succeeded, Solved_To_Acceptable_Level} / OSQP status, or time > budget | n_fail counter | F_rec / MRM | C-C1 |
| M5 Loop overrun | Compute time of the tick | > Δt for 3 consecutive ticks | F_rec; log it. Sync mode means sim time does not drift, but real-time factor < 1 is logged. | — |
| M6 Exception | Any exception from perception, control or ADAS | Each one | Fault event with traceback (SAF-01); severity by module | C-R2 |
| M7 Command plausibility | \|δ\|, \|δ̇\|, a, NaN/Inf | Outside the envelope or non-finite | F_rec (clamped by the envelope); F_fatal on NaN | H-C2 |
| M8 Vehicle state | Collision sensor, lane-invasion sensor | Collision event | MRM (if v > 0) → SAFE_STOP | — (new sensors) |

**Monitor rule.** Monitors are pure functions of the logged inputs, so they can be replayed offline and tested on recorded data.

## 5. Control arbitration

### 5.1 Command sources and priority (ARB-02)

| Priority | Source | Lateral | Longitudinal |
|---|---|---|---|
| 1 | FAULT last-resort | Hold | Full brake |
| 2 | MRM / SAFE_STOP | Best available (MPC → PP → hold) | min(a_mrm ramp, others) |
| 3 | AEB (PARTIAL/FULL/HOLD) | Unchanged (pass-through) | min(a_AEB, others) |
| 4 | Safety envelope | Clamp \|δ\|, \|δ̇\|, a_y | Clamp v ≤ v_max(κ), a, j |
| 5 | Recovery (stuck) | Recovery δ | Recovery reverse / throttle |
| 6 | ACC / TJA | — | a_ACC |
| 7 | Nominal | MPC (ENGAGED) / PP (DEGRADED) | Speed controller |

**Combination rule.**
- **Longitudinal (forward gear only), revised per review M9:** a_cmd = min(a_nominal, a_ACC, a_MRM, a_AEB), taken over the **active** sources. The nominal speed controller (priority 7) is always active in ENGAGED and DEGRADED, so the minimum is always defined. A lower-priority source can never increase acceleration above a higher one's demand (ARB-02).
- **The comfort envelope** (|a|, jerk, v ≤ v_max(κ)) clamps **nominal sources only**. It may be exceeded only by AEB (priority 3) and the FAULT last-resort path (priority 1). The physical limits (a ≥ −μg, |δ| ≤ δ_max) are always applied last.
- **RECOVERY (reverse)** is excluded from the min-rule. It is allowed only in ENGAGED, and any supervisor transition aborts it in the same tick (RECOVERY → FAILED). In the new math-first stack, RECOVERY is **deferred** (it is not part of the surrogate campaign).
- **Lateral:** the highest-priority active source wins. Rate-limited bumpless transfer applies (§5.2).

**Single writer (ARB-01).** Only the arbiter calls `vehicle.apply_control` / `apply_ackermann_control`, exactly once per tick. Enforce it with a test that wraps the actor and counts calls.

### 5.2 Bumpless transfer (CTL-07)

When the lateral source changes from A to B:
1. Initialise B with δ_prev = δ_A(k−1).
2. For the MPC, set u_{−1} = δ_prev and warm-start the primal guess with a shifted sequence.
3. For PP, apply a rate limiter on the output: δ_cmd(k) = δ_prev + sat(δ_B − δ_prev, ±δ̇_max Δt).

**Sizing.** The rate limit is part of the envelope model; the MPC already knows δ̇_max, so CTL-08 still holds. With δ̇_max = 0.5 rad/s, the worst-case transfer of 0.2 rad settles in 0.4 s **[DER]**.

### 5.3 Runtime-assurance view (Simplex) [R-Sha2001]

- **Complex controller:** MPC (and NMPC, experimental).
- **Safety controller:** PP + envelope + MRM, which is simple and analysable.
- **Decision module:** the supervisor guards T5/T6/T9.

**What the Simplex argument needs, and what we have.**
1. A safety controller that keeps the system inside a recoverable set. Our argument is engineering-level, not formal: MRM stops in lane at −3 m/s² from ≤ 60 km/h in about 46 m.
2. Switching early enough that the state is still recoverable when the switch happens.

**Claim.** We claim a *design intent* plus *simulation evidence* (VAL), **not a proof** **[REC]**.

## 6. Formal properties (LTL)

Notation: G = always, F = eventually, X = next (one tick), and U = until. F≤T is bounded "eventually within T", which in discrete time means "within T/Δt ticks". These are **specified, not yet verified**.

### 6.1 Safety properties

| ID | Property | LTL |
|---|---|---|
| P1 | Mutual exclusion of supervisor states | G (exactly one of S0..S7) (by construction: a single state variable) |
| P2 | Single writer | G (writes_per_tick = 1 ∨ state ∈ {INIT, SHUTDOWN}) |
| P3 | AEB not overridden | G (AEB ∈ {PARTIAL, FULL, HOLD} → a_cmd ≤ a_AEB) |
| P4 | MRM latch | G (MRM → X (MRM ∨ SAFE_STOP ∨ FAULT)) |
| P5 | Envelope | G (state ∉ {FAULT} → \|δ_cmd\| ≤ δ_max g(v) ∧ \|Δδ_cmd\| ≤ δ̇_max Δt) |
| P6 | Fault reaction | G (fault_detected → F≤0.2s (state ∈ {DEGRADED, MRM, SAFE_STOP, FAULT})) |
| P7 | No engage while unhealthy | G (X ENGAGED ∧ ¬ENGAGED → H_ok ∧ c ≥ c_engage) |
| P8 | No silent failure | G (exception → X fault_event_logged) |

### 6.2 Liveness properties

| ID | Property | LTL |
|---|---|---|
| L1 | DEGRADED does not persist | G (DEGRADED → F≤T_deg,max (ENGAGED ∨ MRM)) |
| L2 | MRM terminates | G (MRM ∧ no_collision → F≤T_mrm SAFE_STOP), with T_mrm = v_max / \|a_mrm\| + margin |
| L3 | INIT terminates | G (INIT → F≤T_init (STANDBY ∨ FAULT)) |
| L4 | Recovery terminates | G (RECOVERY = DETECTED → F≤T_rec (DONE ∨ FAILED)) |

### 6.3 Verification approach [REC]

The approach is staged:
1. **Table-level checks (unit tests).** Run exhaustive tests over the transition table: every state, every guard combination from a boolean abstraction, and the priority order.
2. **Model checking.** Export the transition table to an SMV or Promela model. The table is data, so generation is mechanical. Check P1–P7 and L1–L4 with NuSMV or SPIN on the boolean abstraction, where the timers are counters. This is *feasible* given about 8 states, 6 regions and boolean guards. It is still **UNVERIFIED** until done.
3. **Runtime monitors.** Implement P3–P6 as runtime assertions in telemetry post-processing. Every campaign run is then checked automatically (VAL-02).

## 7. Feature sub-state notes

- **AEB.** It has its own hysteresis and latch, so release happens only when v < 0.1 m/s or the threat is clear for ≥ 1 s (SAF-03). FCW is advisory and has no actuation.
- **ACC / TJA.** On a cut-in, select a new target with a stable-ID filter: the lead must persist for ≥ 3 ticks. On target loss, ramp to v_set with jerk ≤ j_max. STOP_GO holds the brake at standstill and resumes only on lead motion plus a driver or scenario resume.
- **Recovery (stuck detection).** Detection: commanded throttle > 0.3 ∧ v < 0.2 m/s for > 2 s ∧ no lead within d_0 + 1 m. The reverse manoeuvre is bounded in time and distance. After two failed attempts it goes to FAILED and then MRM. This replaces the duplicated logic in main.py and the arbitrator.
- **LCA (lane-change assist).** This is out of scope for M0–M4 (EXPERIMENTAL). It needs a lateral-trajectory planner and BSW perception that is not oracle-based.

---

## 8. Independent review disposition (opencode / deepseek-v4.1-flash, 2026-11-25)

Each finding was re-checked by the lead against the v1 text. The v1 copy is kept in the session scratchpad.

| ID | Finding (short) | Disposition |
|---|---|---|
| C1 | FAULT absorbing: T1 "*" includes FAULT and outranks T12 | **Fixed** in table v2: T1 excludes FAULT, F_fatal is latched, `reset_and_restart` is the exit, and the entry action runs once |
| H1 | "AEB active" defined two ways | **Fixed**: the single predicate `AEB_asserting` covers PARTIAL, FULL and HOLD |
| H2 | No takeover from DEGRADED; T7's AEB conjunct drops requests | **Fixed**: T14 DEGRADED→STANDBY and T15 MRM→STANDBY added; AEB conjunct removed from T7, since AEB is orthogonal |
| H3 | Collision monitor not wired to any transition | **Fixed**: T6b, with no velocity gate. In STANDBY it is a logged no-op. |
| H5 | No SHUTDOWN from INIT, ENGAGED, DEGRADED or MRM | **Fixed**: T13 fires from every state, priority 0 |
| M3 | ACC gating contradictory | **Fixed**: the region runs in {ENGAGED, DEGRADED}, with the CAP sub-state in DEGRADED |
| M4 | Dead-reckoning bound off by 2× | **Fixed**: 0.29 m at 1° and 60 km/h over 1 s |
| M6 | Priority ties | **Fixed**: priorities unique per source, enforced by a validator test |
| M7 | Undefined symbols | **Fixed**: T_init, v_engage,max, T_stall, T_mrm, T_rec added to §3.3. A completeness test (every guard symbol resolves to config) is planned in `adas/tests/test_statechart.py`. |
| M8 | Unfireable controller-age watchdog | **Fixed**: replaced by the sim-side `frame_stall` |
| M9 | Arbitration min-rule undefined without a priority-7 source; envelope bypass contradicts the table; reverse breaks min | **Fixed** in §5.1 v2 |
| M10 | P6 false from STANDBY and SAFE_STOP; vacuous elsewhere | **Accepted**: P6 becomes `G(fault ∧ ENGAGED → X(state ∈ {DEGRADED, MRM, FAULT}))` plus `G(fault ∧ state ∈ {STANDBY, SAFE_STOP} → X logged)`. Implemented as runtime checks on run logs. |
| M11 | L1 is off by one tick; RECOVERY freezes mid-manoeuvre | **Accepted**: L1 bound becomes T_deg,max + 2Δt. RECOVERY is forced to FAILED on any exit from ENGAGED. (RECOVERY is deferred in the new stack.) |
| M12 | Feature sub-state machines have no release edges | **Accepted**: full sub-state tables with release edges are written in code (`adas/features/aeb.py`, `ldw.py`, `acc.py`), and a test checks that no sub-state is absorbing |
| L1 | P8 not scheduled | **Fixed** (text below supersedes: "check P1–P8 and L1–L4") |
| L2 | Invariant violated for one tick before its guard fires | **Accepted**: invariants are read as `G(S ∧ X S → inv)` |
| L3 | INIT hand brake is an actuation command; P2 exceptions | **Accepted**: exactly one write per tick in every state except SHUTDOWN; INIT writes (δ = 0, a = brake, hand brake on) |
| L4 | Wrong cross-reference; "operator reset" is ambiguous | **Fixed**: the inputs are now `reset_to_standby` and `reset_and_restart` |
| L6 | MRM invariant one-sided | **Accepted**: a_min ≤ a_cmd ≤ a_mrm, with a monotone non-increasing ramp |
