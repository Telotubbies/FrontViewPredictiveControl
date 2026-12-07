# Software Development Life Cycle (SDLC) - adas

Status: **ADOPTED** 2026-12-07. Applies to everything under `adas/`, `cpp/`, `rust/`, `configs/`,
`models/`, `interfaces/`. Legacy code (`legacy/`) is frozen: bug fixes only.

Model: **iterative / V-model hybrid**. Short iterations (1 week) for development; V-model traceability
for safety-relevant functions (requirement -> design -> code -> test -> validation).
Reference standards (guidance, not certification): ISO 26262 (functional safety), ISO 21448 SOTIF,
ISO/SAE 21434 (cybersecurity), UL 4600 (safety case), ASPICE (process).

Related: `docs/design/ROADMAP.md`, `docs/design/CPP_RUST_MIGRATION.md`,
`docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md`, `adas/safety/docs/REQUIREMENTS_TRACE.md`, `STANDARDS.md`.

---

## 1. Roles

| Role | Responsibility | Gate it owns |
|---|---|---|
| Product owner (user) | priorities, acceptance, release go/no-go | G0, G6 |
| Orchestrator | scope, split work, assign to dev roles | G1 |
| dev-control | control, planning, safety layer | - |
| dev-ai | perception, localization, prediction, training | - |
| Tech lead | design + code review, architecture consistency | G3 |
| QA reviewer | tests, edge cases, CARLA validation | G4, G5 |
| Safety owner | hazard analysis, safety case, RSS/monitor changes | G2 (safety items), G5 |
| git-ops | branches, commits, PRs, releases | G6 |

Agents in `.claude/agents/` map 1:1 to these roles. One person/agent may hold several roles, but the
author of a change never approves its own G3.

## 2. Phases and gates

| Phase | Input | Activities | Output (artifact) | Gate |
|---|---|---|---|---|
| 0 Intake | idea, bug, metric miss | triage, classify (feature / bug / perf / safety / chore) | GitHub issue with label + priority | **G0** accepted into backlog |
| 1 Requirements | issue | write requirement (`REQ-<area>-<n>`), acceptance criteria, ODD impact | entry in `docs/requirements/` and trace table | **G1** testable criteria exist |
| 2 Hazard & design | requirement | HARA delta, design note or ADR, interface change in `interfaces/` | `docs/design/*.md`, `docs/adr/NNNN-*.md` | **G2** design reviewed; safety items signed by safety owner |
| 3 Implementation | design | code behind an opt-in flag/config, unit tests, docs | PR | **G3** code review approved |
| 4 Verification | PR | CI (lint, type, unit, parity/identity, build 3 languages), coverage | green CI, test report | **G4** all checks pass |
| 5 Validation | merged-candidate | CARLA smoke (4 routes), full SIM + REAL suite for behaviour changes, holdout only at release | eval report in `docs/reports/` | **G5** acceptance met, no regression |
| 6 Release | validated build | version bump, CHANGELOG, tag, model manifest freeze | `vX.Y.Z` tag, release notes | **G6** go/no-go |
| 7 Operate & monitor | release | telemetry review, incident handling | incident / postmortem docs | - |
| 8 Maintain / retire | feedback | refactor, deprecate flags, migrate (C++/Rust) | deprecation notes | - |

A change may skip phases only as listed in section 12 (change classes).

## 3. Requirements

- ID format: `REQ-<AREA>-<NNN>`; areas: `PER` perception, `LOC` localization, `PRD` prediction,
  `PLN` planning, `CTL` control, `SAF` safety, `SUP` supervisor, `HMI`, `CAN`, `SYS` system, `PERF`.
- Each requirement: statement, rationale, acceptance criteria (measurable), verification method
  (unit / parity / CARLA / analysis), ODD scope, safety relevance (QM / ASIL-like A-D tag).
- Traceability: `adas/safety/docs/REQUIREMENTS_TRACE.md` maps REQ -> design doc -> code -> test id ->
  eval metric. Every PR touching a REQ updates the trace row.
- Top-level product requirements (REAL done-definition): 0 collisions, 0 red-light runs,
  DS >= 0.9 x SIM baseline, completion >= 90 % of baseline, loop p99 < 45 ms (36 non-holdout routes).

## 4. Design

- Architecture docs in `docs/design/` (UPPER_SNAKE.md). Decisions in `docs/adr/NNNN-kebab-title.md`
  (context, decision, alternatives, consequences, status).
- Interfaces defined once in `interfaces/` and code-generated; breaking changes need an ADR and a
  version bump of the message.
- Truth boundary: the online REAL path may read only sensors + offline HD map. Simulator truth is
  allowed only in eval, labels for training, and scenario setup (enforced by `--sensor-only` guard).
- Every new behaviour is opt-in (flag or config key); defaults change only after G5.

## 5. Implementation standards

| Language | Style / lint | Types | Docs |
|---|---|---|---|
| Python 3.12 | ruff (format + lint) | mypy, strict for new modules | module docstring states purpose, units, frame, status tag |
| C++20 | clang-format, clang-tidy, `-Wall -Wextra -Werror` | - | Doxygen on public headers |
| Rust stable | rustfmt, clippy `-D warnings` | - | rustdoc on public items |

- Naming: see `docs/design/CPP_RUST_MIGRATION.md` section 4.
- Units SI, angles rad, frames documented (path frame: s forward, l / e_y right positive).
- Status tags in code: `[SIM-SURROGATE]`, `[SIM-CARLA, not validated]`, `[VALIDATED]`.
- No secrets, weights, datasets or run outputs in git. Files > 1 MB need review.
- File size guideline: < 600 lines per module; split above 1 000.

## 6. Branching, commits, reviews

- Trunk: `adas` (integration) -> `main` (releases). Work branches: `feat/`, `fix/`, `perf/`, `safety/`,
  `chore/`, `docs/` + short kebab name.
- Conventional Commits; scope = domain (`perception`, `localization`, `control`, `safety`, ...).
  Commit body states measured effect (numbers) for behaviour changes.
- PR template: problem, change, REQ ids, evidence (tests, parity, CARLA numbers), risk, rollback.
- Review: >= 1 approval (tech lead); safety-relevant (`safety/`, `supervisor/`, `rss`, AEB, monitors,
  actuation limits) need the safety owner too.
- Never force-push shared branches; never merge red CI.
- Automation permission: agents may commit + push to `adas` when G3-G5 checks pass (user-granted).

## 7. Verification (testing)

| Level | What | Tool | When |
|---|---|---|---|
| Unit | functions, math, edge cases, property tests | pytest + hypothesis, GoogleTest, cargo test | every PR |
| Identity / parity | flags-off output bit-identical (Python); native vs Python within tolerance | `tools/parity/` (ident.py, cmp_ident.py) | every PR touching `adas/` |
| Integration | stack wiring, surrogate sim scenarios | pytest `adas/tests/test_*integration*` | every PR |
| Static | lint, types, clang-tidy, clippy, license scan (cargo-deny, pip-licenses) | CI | every PR |
| Performance | per-stage latency, loop p50/p99 | `tools/profile_loop.py`, Google Benchmark | perf PRs, weekly |
| Fault injection | CAN drops, camera outage, GNSS loss, solver failure | `adas/sim/fault_suite.py` | safety PRs, release |
| Coverage | line >= 80 % for new code; 100 % of statechart transitions | coverage.py, llvm-cov | release |

Known-flaky tests are listed in `docs/process/FLAKY_TESTS.md` with owner and fix date; currently
`test_record`, `test_sound`, `test_mpc::test_solve_time_p99_under_5ms` (timing under parallel load).

## 8. Validation (simulation)

- Simulator: **CARLA 1.0 only**, `-RenderOffScreen -nosound -quality-level=Low`, one server per GPU
  (12 GB), restart every N runs (frozen-NPC mitigation).
- Configs: **SIM** and **REAL** only (`adas/eval/leaderboard.py`, later `configs/eval/leaderboard.yaml`).
- Route sets: 36 non-holdout routes (`adas/eval/routes_v1.json`) for development; 4 holdout routes
  (`holdout: true`) run **only** at release, labelled, never tuned on afterwards.
- Smoke set: Town01_s42, Town04_s99, Town05_s18, Town10_s129.
- Metrics: completion, Driving Score, collisions, red-light runs, SAFE_STOP %, max|e_y| (median and
  worst route), loop p50/p99, localization error, perception recall/precision.
- Statistics: traffic is non-deterministic; behaviour claims need >= 2 seeds or the full suite. A single
  run is reported as anecdotal.
- Reports: `docs/reports/YYYY-MM-DD-<topic>.md` with command, commit hash, config, table.
- Acceptance thresholds are never lowered to pass; misses are reported as misses.

## 9. ML lifecycle (MLOps)

| Step | Rule |
|---|---|
| Data collection | CARLA 1.0, spawns/weather disjoint from eval routes; never from holdout; truth only as labels |
| Dataset | recipe in `data/recipes/<name>.yaml` (towns, spawns, weather, sensors, count, seed); data in `~/fvpc_data` |
| Split | train / val by drive (no frame leakage); val fixed per dataset version |
| Training | code in `adas/train/`; config + seed logged; no RL |
| Evaluation | offline metric on val (IoU, recall/precision per class, ADE/FDE) + CARLA smoke |
| Registry | `models/manifest.yaml`: id `<task>-<arch>-<data>-v<N>`, path/URL, sha256, license, base weights, metrics, dataset version |
| Promotion | a model is enabled in REAL only if offline metric improves AND CARLA smoke does not regress |
| Deployment | ONNX / TensorRT engine built reproducibly; engine version tied to model id |
| Monitoring | per-run perception health stats; drift = metric drop on the fixed val set |

## 10. Security and licensing

- Dependencies pinned (`uv.lock`, `Cargo.lock`, `conanfile`/`vcpkg.json`); weekly vulnerability scan
  (pip-audit, cargo-audit).
- Licenses: MIT / BSD / Apache preferred; LGPL only dynamically linked and recorded; no GPL or
  non-commercial code in the online path. Recorded in `docs/design/OPEN_SOURCE_COMPONENTS.md`.
- Downloaded code/weights: fresh directory, read install scripts before running, verify sha256.
- Secrets: never in git; tokens in user credential stores only, scoped to this repo.
- CAN interface: message authentication/CRC per `adas/canbus`; threat notes per ISO/SAE 21434.

## 11. Safety management

- Hazard analysis (HARA) in `docs/safety/HARA.md`; safety goals map to monitors M1-M9, RSS, AEB,
  supervisor states (ENGAGED / DEGRADED / MRM / SAFE_STOP).
- Safety case outline (UL 4600 style) in `docs/safety/SAFETY_CASE.md`: claims, arguments, evidence
  (test ids, eval reports).
- Any change to safety logic: G2 safety sign-off, fault-injection suite, full SIM + REAL suite.
- Status: all results are `[SIM-CARLA, not validated]`. **Nothing here is road-ready.**

## 12. Change classes

| Class | Examples | Required phases |
|---|---|---|
| Docs | `docs/**` only | 3, review |
| Chore | CI, tooling, refactor without behaviour change | 3, 4 (identity/parity must pass) |
| Feature (opt-in) | new flag, new module | 1-5 (smoke only) |
| Default change | flipping a flag/config default, model promotion | 1-5 with full suite |
| Safety | monitors, RSS, AEB, supervisor, actuation limits | all, with safety owner |
| Release | version tag | 5 full + holdout, 6 |

## 13. Release management

- Semantic versioning `MAJOR.MINOR.PATCH` for the `adas` package; native libs share the version.
- Release checklist: full SIM + REAL suite, holdout run, CHANGELOG, model manifest frozen, configs
  tagged, docs updated (README results table), tag `vX.Y.Z` on `main`.
- Rollback: previous tag + previous model manifest; configs are versioned so a default can be reverted
  by config alone.

## 14. Operations (simulation infrastructure)

- Machine: RTX 3080 Ti 12 GB, CARLA 1.0 at `~/carla/Carla-1.0/Carla-1.0-Linux-Shipping`.
- GPU lock: one CARLA server; training stops CARLA first; check `nvidia-smi` before jobs.
- Long jobs: `setsid nohup`, logs under the run directory; restart CARLA every few runs.
- Disk: datasets < 100 GB; clean caches (pip, uv) periodically.
- Incidents (crash, frozen NPCs, OOM): note in `docs/runbooks/INCIDENTS.md` with cause and fix.

## 15. Documentation map

| Doc | Purpose |
|---|---|
| `README.md`, `adas/README.md` | overview, results, how to run |
| `docs/process/SDLC.md` | this process |
| `docs/design/ROADMAP.md` | work streams and status |
| `docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md` | REAL architecture, truth-leak audit |
| `docs/design/OPEN_SOURCE_COMPONENTS.md`, `TRAINING.md` | third-party components, training |
| `docs/design/CPP_RUST_MIGRATION.md` | migration plan, repo layout, naming |
| `docs/adr/` | decisions |
| `docs/requirements/`, `adas/safety/docs/REQUIREMENTS_TRACE.md` | requirements + traceability |
| `docs/safety/` | HARA, safety case |
| `docs/reports/` | evaluation reports |
| `docs/runbooks/` | how to run SIM / REAL / training, incidents |

## 16. Definition of Done (per change)

- [ ] Requirement / issue linked; acceptance criteria met with numbers.
- [ ] Opt-in or default-change class handled per section 12.
- [ ] Unit tests added; CI green (lint, types, unit, identity/parity, builds).
- [ ] CARLA smoke (behaviour changes) or full suite (default/safety changes) - no regression.
- [ ] Docs, trace table, CHANGELOG, model manifest updated as applicable.
- [ ] Reviewed and approved (safety owner for safety class).
