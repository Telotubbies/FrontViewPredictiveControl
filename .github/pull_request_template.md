<!-- Provenance: Updated per docs/process/SDLC.md §6 (PR template), §12 (Change classes), and §16 (Definition of Done). -->

## Problem

<!-- What issue, metric miss, or requirement motivates this change? -->

## Change

<!-- Concise summary of the implementation or documentation change. -->
- `path/to/file.py` — `<description>`

## Change Class (SDLC §12)

<!-- Select one: Docs | Chore | Feature (opt-in) | Default change | Safety | Release -->
- [ ] `Docs` (`docs/**` only — phase 3 + review)
- [ ] `Chore` (CI, tooling, refactor without behaviour change — phases 3–4, parity required)
- [ ] `Feature (opt-in)` (behind flag/config — phases 1–5, CARLA smoke)
- [ ] `Default change` (flag/config default flip or model promotion — phases 1–5, full suite)
- [ ] `Safety` (monitors, RSS, AEB, supervisor, actuation limits — all phases + safety owner sign-off)
- [ ] `Release` (version bump / tag — phase 5 full + holdout, phase 6)

## REQ IDs

<!-- List affected REQ-<AREA>-<NNN> IDs (e.g., REQ-SAF-001) and confirm adas/safety/docs/REQUIREMENTS_TRACE.md is updated if applicable. -->
- `REQ-...`

## Evidence

<!-- Paste exact commands and measured numbers (tests, identity/parity, CARLA smoke/full suite). -->
- **Unit / Integration:** `pytest adas/tests -v`
- **Identity / Parity (`tools/parity/`):** `<N/A or result>`
- **CARLA Validation (`docs/reports/YYYY-MM-DD-<topic>.md`):** `<N/A or link + key metrics>`

## Risk

<!-- What could go wrong? ODD, latency, safety envelope, or regression risk. -->

## Rollback

<!-- How to revert safely (e.g., flip opt-in flag off, revert config, revert commit). -->

## Definition of Done (SDLC §16)

- [ ] Requirement / issue linked; acceptance criteria met with numbers.
- [ ] Opt-in or default-change class handled per SDLC §12.
- [ ] Unit tests added; CI green (lint, types, unit, identity/parity, builds).
- [ ] CARLA smoke (behaviour changes) or full suite (default/safety changes) — no regression.
- [ ] Docs, trace table (`REQUIREMENTS_TRACE.md`), `CHANGELOG.md`, and `models/manifest.yaml` updated as applicable.
- [ ] Reviewed and approved (Tech lead for G3; Safety owner for safety-class changes).
