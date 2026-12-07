# ADR-NNNN: Short Kebab-Case Decision Title

> **Template Notice:** Copy this file to `docs/adr/NNNN-kebab-title.md` (next sequential 4-digit number). ADRs are **immutable once Accepted**; to reverse or modify a decision, write a new ADR that sets `Supersedes: ADR-NNNN` and update the old ADR's status to `Superseded by ADR-MMMM`.
>
> **Why ADRs in FrontViewPredictiveControl:** In a hybrid Python/C++/Rust ADAS project spanning multiple agents and 1-week iterations, architectural rationale is easily lost across commits. Lightweight Markdown ADRs co-located in Git satisfy Gate **G2** (`docs/process/SDLC.md` §2 & §4), remain diffable in PR review, and prevent future contributors from re-introducing rejected shortcuts (such as truth leaks or unflagged default changes).

---

## Status

`PROPOSED` | `ACCEPTED` | `DEPRECATED` | `SUPERSEDED BY ADR-MMMM`

- **Date:** YYYY-MM-DD
- **Owner / Approver:** `<Role>` (Tech Lead for Gate G2; Safety Owner required if safety-relevant per SDLC §1 & §12)
- **Change Class:** `Docs` | `Chore` | `Feature (opt-in)` | `Default change` | `Safety` | `Release`

---

## Context

Describe the concrete engineering problem, operational constraints, and project forces driving this decision.
- Reference real measurements, failure modes, audits, or roadmap bottlenecks in FrontViewPredictiveControl (e.g., 12 GB RTX 3080 Ti VRAM limit, 20 Hz / 50 ms tick budget, CARLA 1.0 non-determinism, safety invariants).
- State what breaks or becomes unmaintainable if we do nothing.

---

## Decision

State the architectural decision clearly in active voice ("We will ...").
- Specify exact boundaries, invariants, interfaces (`interfaces/`), flags/configs (`configs/`), or workflow rules.
- Define what is **in scope** and what is **explicitly forbidden**.

---

## Design Principles Applied

Explicitly name the software/systems engineering principles used and explain **why each principle fits this specific project** (not generic textbook definitions):

| Principle | How It Is Applied Here | Why It Matters for FrontViewPredictiveControl |
|---|---|---|
| `<Principle Name>` | `<Concrete mechanism in repo>` | `<Specific failure mode prevented or property gained>` |

---

## Alternatives Considered

Document at least two credible alternatives that were evaluated and rejected, with objective reasons:

1. **Alternative A — `<Name>`:**
   - *Summary:* ...
   - *Why rejected:* ...
2. **Alternative B — `<Name>`:**
   - *Summary:* ...
   - *Why rejected:* ...

---

## Consequences

### Positive
- Measurable or structural improvements gained by adopting this decision.

### Negative / Trade-offs
- Ongoing engineering costs, latency/boilerplate overhead, or constraints accepted deliberately.

### Risks & Mitigations
| Risk | Mitigation |
|---|---|
| `<Risk>` | `<Concrete guard, test, or review gate>` |

---

## Traceability

- **Requirements:** `REQ-<AREA>-<NNN>` (link to `docs/requirements/REQ_ADAS_V1.md`)
- **Safety / HARA:** `H-XX`, `SG-XX` (if applicable; link to `docs/safety/HARA.md`)
- **Related Design Docs:** `docs/process/SDLC.md`, `docs/design/*.md`
- **Implementation Anchors:** `<file paths / classes / tools>`
- **Verification / Fitness Tests:** `<pytest / CTest / cargo test / CI workflow>`
- **SDLC Gates:** G2 (Design Review), G3 (Code Review), G4 (CI Verification), G5 (CARLA Validation)
