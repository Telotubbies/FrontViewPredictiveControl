# ADR-0001: Iterative / V-Model Hybrid SDLC and Role Separation

## Status

**ACCEPTED** — 2026-12-07

- **Date:** 2026-12-07
- **Owner / Approver:** Tech Lead & Safety Owner (Gate G2), Product Owner (SDLC Adoption)
- **Change Class:** Safety / Process Governance (applies to `adas/`, `cpp/`, `rust/`, `configs/`, `models/`, `interfaces/`)

---

## Context

FrontViewPredictiveControl (`adas/`) operates at the intersection of two conflicting engineering pressures:

1. **Rapid ML, perception, and simulation iteration:** Work streams in `docs/design/ROADMAP.md` (learned lane U-Net, PointPillars 3D detection, MTR-lite prediction, BEV fusion, CARLA 1.0 evaluation tuning, and C++/Rust migration) evolve weekly and require fast experimental feedback loops on a single RTX 3080 Ti (12 GB) workstation.
2. **Safety-critical control and verification rigor:** The same stack contains lateral MPC, AEB, RSS safety envelopes, runtime monitors M1–M9, and a formal Supervisor statechart (`INIT -> STANDBY -> ENGAGED -> DEGRADED -> MRM -> SAFE_STOP -> FAULT -> SHUTDOWN`). Unreviewed edits or unmeasured threshold changes can silently break collision avoidance, introduce simulator truth leaks, or invalidate safety arguments.

Historically, pure agile iteration without traceability led to undocumented parameter tweaks and unverified claims, while a rigid waterfall V-model would stall perception R&D and C++ porting. In addition, the repository already uses multi-agent specialization under `.claude/agents/` (`orchestrator`, `dev-control`, `dev-ai`, `tech-lead`, `qa-reviewer`, `git-ops` — documented in `.claude/agents/README.md` and `STANDARDS.md`), which needed formal phase gates (G0–G6) and an explicit independence rule so that an author never approves their own changes.

---

## Decision

We adopt an **Iterative / V-Model Hybrid SDLC** as specified in [`docs/process/SDLC.md`](../process/SDLC.md):

1. **Short 1-week iterations** govern planning, implementation, and incremental integration on the `adas` trunk (`main` reserved for validated releases).
2. **V-Model bidirectional traceability** governs every behavior-changing and safety-relevant item across Phases 0–8 and Gates **G0–G6**:
   - *Left side of the V:* Issue intake (G0) -> atomic `REQ-<AREA>-<NNN>` requirement (G1) -> HARA delta + design doc / ADR (G2) -> opt-in implementation + code review (G3).
   - *Right side of the V:* Automated CI verification — lint, types, unit, identity/parity, builds (G4) -> CARLA 1.0 smoke / full SIM + REAL validation and holdout at release (G5) -> SemVer release tag, frozen `models/manifest.yaml`, and CHANGELOG (G6).
3. **Automotive standards as engineering guidance (explicitly NOT certification):**
   - **ISO 26262:** Functional safety structure (item definition, HARA, ASIL-like criticality guidance, verification independence).
   - **ISO 21448 (SOTIF):** Functional insufficiencies, triggering conditions (`adas/safety/docs/SOTIF_TRIGGERING_CONDITIONS.md`), and ML perception residual risk.
   - **ISO/SAE 21434:** Dependency pinning, vulnerability scanning, and CAN-FD message authentication/CRC threat notes.
   - **UL 4600:** Structured Claims -> Arguments -> Evidence safety case (`docs/safety/SAFETY_CASE.md`) with mandatory disconfirming evidence.
   - **ASPICE:** Traceable engineering process and work-product consistency.
   - Per `DOC-01` (`adas/tests/test_safety_docs.py`), all documents MUST clearly state `[SIM-CARLA, not validated]` and MUST NOT claim regulatory or ISO compliance.
4. **Role separation mapped 1:1 to `.claude/agents/`:**
   - Product Owner (user) owns **G0, G6**; Orchestrator owns **G1**; `dev-control` & `dev-ai` implement; Tech Lead owns **G3** (and architectural G2); QA Reviewer owns **G4, G5**; Safety Owner owns **G2 (safety items), G5**; `git-ops` executes **G6**.
   - **Hard independence invariant:** One person or agent may hold multiple roles, **but the author of a change NEVER approves its own G3**. Any change touching `safety/`, `supervisor/`, RSS, AEB, monitors, or actuation limits MUST additionally receive **Safety Owner** sign-off at G2 and G5.
5. **Risk-proportional Change Classes (SDLC §12):** `Docs`, `Chore`, `Feature (opt-in)`, `Default change`, `Safety`, and `Release` determine which phases and CARLA test suites are mandatory, preventing heavy ceremony on trivial doc/chore edits while locking down default flips and safety logic.

---

## Design Principles Applied

| Principle | How It Is Applied Here | Why It Matters for FrontViewPredictiveControl |
|---|---|---|
| **Separation of Duties (Independent Review)** | Author cannot approve own G3; Safety Owner co-signs safety-class G2/G5; `.claude/agents/` splits dev, tech-lead, qa-reviewer, and git-ops. | Prevents confirmation bias in safety-critical control/perception edits (such as the historical curvature double-counting bug in H-04 that survived unit tests until independent review and CARLA runs). |
| **Traceability-by-Construction (V-Model)** | Every behavior PR links `REQ -> ADR/Design -> Code -> Test -> Eval Report` via `docs/requirements/` and `adas/safety/docs/REQUIREMENTS_TRACE.md`. | Makes it verifiable that safety goals (SG-01..SG-07) and roadmap exit criteria (`0` collisions, `p99 < 45 ms`) are backed by real executing tests rather than stale docs. |
| **Risk-Proportional Tailoring** | 6 Change Classes in SDLC §12 scale verification from lint+parity (`Chore`) up to fault-injection + full 36-route SIM/REAL (`Safety`) and 4-route holdout (`Release`). | Preserves 1-week iteration speed on a single-GPU workstation (where a full 36-route CARLA suite is expensive) without relaxing safety gates where they matter. |
| **Defense-in-Depth Quality Gates** | Sequential gates G0–G6 catch requirement ambiguity (G1), architectural/hazard flaws (G2), code defects (G3), regressions (G4), and closed-loop failures (G5) before release (G6). | Catching a truth leak or unstable MPC change at G2/G4 takes seconds on CPU; catching it only at G5 wastes hours of RTX 3080 Ti CARLA compute. |
| **Honest Status Tagging (`DOC-01`)** | Mandatory `[SIM-SURROGATE]` / `[SIM-CARLA, not validated]` tags and non-compliance banners enforced by `adas/tests/test_safety_docs.py`. | Eliminates accidental overclaiming in an academic/research ADAS stack that uses ISO/UL concepts for rigor without vehicle-level certification. |

---

## Alternatives Considered

1. **Alternative A — Pure Agile / Scrum without V-Model Traceability or Formal Gates:**
   - *Summary:* Rely solely on GitHub issues, ad-hoc PR reviews, and manual CARLA spot-checks.
   - *Why rejected:* Already proved insufficient during early development — safety-relevant changes lacked HARA updates, thresholds drifted without baseline comparisons, and evaluation reports were not linked to requirements or commit hashes. Incompatible with ISO 26262 / UL 4600 safety discipline.
2. **Alternative B — Strict Waterfall V-Model (Full Freeze Before Coding):**
   - *Summary:* Complete all requirements, HARA, full architecture, and interface specs for SIM, REAL, and C++/Rust before writing or training any models.
   - *Why rejected:* ML perception (U-Net, PointPillars, MTR-lite) and CARLA 1.0 sensor noise characteristics require empirical iteration to discover actual failure modes (e.g., frozen NPCs, depth scale error `AbsRel 0.213`, Python `p99 ~80 ms`). Waterfall locks in unverified assumptions.
3. **Alternative C — Single Full-Stack Agent / Self-Approved Commits:**
   - *Summary:* Allow one developer/agent to design, implement, test, and merge safety changes unilaterally.
   - *Why rejected:* Violates ISO 26262-8 independence principles and `.claude/agents/README.md` gating rules (`git-ops` refuses to push without `tech-lead` + `qa-reviewer` approval).

---

## Consequences

### Positive
- Provides auditable end-to-end traceability from `REQ-SYS-001`/`REQ-SAF-001` down to pytest functions and CARLA evaluation reports.
- Protects the `adas` trunk and RTX 3080 Ti compute budget by filtering defects at G2–G4 before invoking expensive G5 CARLA suites.
- Establishes clear accountability across `.claude/agents/` roles and prevents self-approval of safety-critical code.

### Negative / Trade-offs
- Adds lightweight documentation overhead per feature/safety PR (updating `REQUIREMENTS_TRACE.md`, PR template checklists, and ADRs for architectural shifts).
- Requires strict discipline to respect Change Class rules (e.g., never silently flipping a default flag inside a `Chore` or `Feature` PR).

### Risks & Mitigations
| Risk | Mitigation |
|---|---|
| Gate ceremony slows down small refactors | Change Class table (SDLC §12) exempts `Docs` and `Chore` from CARLA validation while enforcing fast automated identity/parity checks. |
| Traceability docs drift from code | `adas/tests/test_safety_docs.py` and `adas/tests/test_sdlc_gates.py` verify document structure, required sections, and cited test functions automatically in CI (G4). |
| Multi-hat agent accidentally self-approves | Explicit G3 rule in SDLC §1 & PR template checklist requires a distinct reviewer role for every PR. |

---

## Traceability

- **Requirements:** `REQ-SYS-001`, `REQ-SYS-003`, `REQ-SAF-001` (`docs/requirements/REQ_ADAS_V1.md`)
- **Safety / HARA:** `DOC-01` (`adas/safety/docs/REQUIREMENTS_TRACE.md`), `docs/safety/HARA.md`, `docs/safety/SAFETY_CASE.md`
- **Related Design Docs:** `docs/process/SDLC.md`, `STANDARDS.md`, `.claude/agents/README.md`
- **Verification / Fitness Tests:** `adas/tests/test_safety_docs.py`, `adas/tests/test_sdlc_gates.py`, `.github/workflows/adas-ci.yml`
- **SDLC Gates:** G0–G6 (establishes the gate framework itself)
