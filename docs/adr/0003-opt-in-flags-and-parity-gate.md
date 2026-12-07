# ADR-0003: Opt-In Feature Flags, Bit-Identical Baseline Identity Gate, and Strangler-Fig Native Migration

## Status

**ACCEPTED** — 2026-12-07

- **Date:** 2026-12-07
- **Owner / Approver:** Tech Lead & Safety Owner (Gate G2)
- **Change Class:** Architecture / Process (applies to `adas/`, `cpp/`, `rust/`, `configs/`, `tools/parity/`)

---

## Context

FrontViewPredictiveControl faces two simultaneous engineering challenges on its single integration trunk (`adas`):

1. **Protecting baseline safety during weekly feature delivery:** Multiple work streams land concurrently on `adas` — learned perception adapters, BEV late fusion, lattice/PJSO planning, behavior lane change, RSS envelopes, perception health monitors, and traffic-light plausibility filters. In an earlier workflow without strict default-off isolation, integrating an untuned module (such as `perception_health` causing 22–24% false `SAFE_STOP` ticks in `H-12`, or behavior planning altering corridor checks) could silently alter baseline closed-loop behavior across unrelated scenarios.
2. **Closing the real-time latency gap (`~75–85 ms` -> `< 45 ms` p99) via C++20 and Rust migration:** Per `docs/design/CPP_RUST_MIGRATION.md` and `REQ-PERF-001`, Python REAL loop latency (`~75–85 ms` p99) exceeds the `45 ms` 20 Hz budget (`dt = 50 ms`). Achieving `< 45 ms` (stretch `< 25 ms`) requires porting GPU compute modules (lane U-Net TensorRT, PointPillars TensorRT, EKF/small_gicp, lattice/OSQP, MPC, RSS) to **C++20** (`cpp/`) and deterministic safety services (Supervisor statechart, Monitors M1–M9, CAN-FD, telemetry) to **Rust** (`rust/`). A "big-bang" rewrite would freeze driving improvements for months and risk introducing subtle numerical or statechart regressions without a reference oracle.

---

## Decision

We combine **Trunk-Based Development with Opt-In Feature Flags**, an automated **Bit-Identical Baseline Identity Gate**, and an incremental **Strangler-Fig Migration** to C++20 and Rust:

1. **Opt-In by Default (Decouple Integration from Activation):**
   - Every new driving behavior, safety option, ML model, or native backend **SHALL** ship behind an explicit opt-in flag or configuration key (e.g., `StackConfig` boolean flags or `configs/stack/*.yaml` keys such as `impl: python | native`), defaulting to **OFF / `python`** on merge (`docs/process/SDLC.md` §4 & §12).
   - Landing an opt-in feature is classified as `Feature (opt-in)` (requires Phases 1–5 with 4-route CARLA smoke).
   - Flipping a default flag, enabling a module by default, or promoting a model in `REAL` is classified as `Default change` (or `Safety` if safety-relevant) and is **strictly forbidden** until Gate **G5** passes the **full 36-route SIM + REAL CARLA suite** (`>= 2` seeds) with zero regression (SDLC §8 & §12).
2. **Bit-Identical Baseline Identity Gate (Python) & Tolerance-Based Parity (Native):**
   - Every PR touching `adas/` **SHALL** pass the deterministic baseline identity check in Gate **G4** (`tools/parity/ident.py` + `tools/parity/cmp_ident.py` in `.github/workflows/adas-ci.yml`): with all flags at default, the surrogate simulation trajectory and summary fingerprint MUST be **exact bit-identical** to the baseline.
   - When porting a module to C++20 (`nanobind` `adas_native`) or Rust (`PyO3` `adas_rs`), bit-exact float identity across compilers/GPU kernels is replaced by **documented tolerance-based parity** against the Python reference implementation on the full identity scenario catalogue:
     - Deterministic double-precision CPU math (EKF, MPC, RSS, lattice): default `atol = 1e-9`, `rtol = 1e-7`.
     - Float32 / FP16 TensorRT GPU perception: documented per-module metric parity (e.g., lane IoU / box match tolerance) in the migration PR.
     - Discrete logic (Rust Supervisor statechart and Monitors M1–M9): **exact discrete identity** on all statechart table transitions and fault-injection outcomes.
3. **Strangler-Fig Migration by Role (`docs/design/CPP_RUST_MIGRATION.md`):**
   - Modules are ported one at a time behind `adas/native/` thin selector wrappers (`impl: python | native`), keeping a single schema source of truth in `interfaces/` (`*.fbs` / `*.msg` codegen).
   - **Language by runtime role:**
     - **C++20** for compute-heavy / GPU / numeric libraries (`adas_perception`, `adas_localization`, `adas_prediction`, `adas_planning`, `adas_control`, `adas_safety` RSS) where TensorRT, CUDA, Eigen, OSQP/acados, and `small_gicp` are native.
     - **Rust (stable)** for safety-critical orchestration and I/O services (`adas-supervisor`, `adas-monitors`, `adas-canbus`, `adas-telemetry`, `adas-bridge`) where compile-time memory safety and fearless concurrency prevent crashes and data races.
     - **Python 3.12** remains permanently for CARLA bridge glue, evaluation (`adas/eval/`), training (`adas/train/`), and parity/profiling tooling (`tools/`).
   - **Safe retirement rule:** The Python reference implementation of a ported module is deleted **only after** `impl: native` has been flipped to default and passed one full SIM + REAL CARLA validation suite without regression.

---

## Design Principles Applied

| Principle | How It Is Applied Here | Why It Matters for FrontViewPredictiveControl |
|---|---|---|
| **Trunk-Based Development + Feature Toggles** | All work integrates weekly into `adas` behind default-off `StackConfig` / YAML flags (`lka_enabled`, `bsw_enabled`, `hmi_enabled`, `shield_in_loop`, `impl: python\|native`). | Eliminates long-lived merge conflicts across `dev-control` and `dev-ai` while guaranteeing that incomplete or experimental features cannot destabilize the default driving stack. |
| **Bit-Identical Regression Invariant** | `tools/parity/ident.py` + `cmp_ident.py` verify exact output equality with flags off on every `adas/` PR in `< 5 s` on CPU. | Acts as an instantaneous mathematical proof that a `Chore` refactor or `Feature (opt-in)` PR introduced **zero** unintended side effects on the default path — without spending hours of RTX 3080 Ti CARLA time. |
| **Strangler-Fig Pattern (Parallel Change)** | Each Python module is shadowed by a C++/Rust implementation behind `adas/native/` (`impl: python \| native`) until parity + G5 CARLA pass, then flipped and retired. | Directly addresses `REQ-PERF-001` (closing the `~75–85 ms` -> `< 45 ms` gap starting in Phase 1 with TensorRT lane + PointPillars) while keeping the stack continuously runnable and verifiable at every single commit. |
| **Open-Closed Principle (OCP)** | `stack_step` and `adas/native/` extend behavior via new opt-in strategies and config selectors rather than mutating proven baseline execution paths. | Preserves the validity of existing unit tests (`test_default_config_keeps_the_stack_behaviour_free`, `test_shield_off_is_the_default_and_logs_no_shield_columns`) while new capabilities mature. |
| **Polyglot Architecture by Runtime Profile** | C++20 for GPU/numeric compute, Rust for memory-safe statecharts/CAN/monitors, Python for sim glue and ML training, unified by `interfaces/` codegen. | Uses the strongest automotive ecosystem tool for each job (TensorRT/OSQP in C++, zero-UB safety services in Rust, PyTorch/CARLA in Python) without hand-duplicated structs. |

---

## Alternatives Considered

1. **Alternative A — Long-Lived Feature Branches (GitFlow) Without Feature Flags:**
   - *Summary:* Develop BEV fusion, RSS, C++ perception, and Rust monitors on separate multi-week branches and merge only when fully complete.
   - *Why rejected:* Creates severe merge conflicts in central hubs (`adas/sim/pipeline.py`, `adas/carla_bridge/sensor_only.py`), delays CI feedback, and makes it nearly impossible to bisect which change caused a CARLA Driving Score regression.
2. **Alternative B — Big-Bang Rewrite of `adas/` in Pure C++ (or Pure Rust):**
   - *Summary:* Freeze Python `adas/` completely and rewrite the entire stack in one language before switching over.
   - *Why rejected:* Halts Stream 1 driving-quality progress (`0` collisions, `DS >= 0.9 × SIM`), loses the executable Python reference oracle needed for differential parity testing, and forces either sacrificing TensorRT/OSQP ergonomics (pure Rust) or memory-safety guarantees on CAN/supervisor services (pure C++).
3. **Alternative C — Flipping Defaults Immediately Upon Passing Unit Tests:**
   - *Summary:* Enable new modules/models by default as soon as unit tests and 4-route smoke pass.
   - *Why rejected:* Surrogate unit tests and 4 smoke routes do not catch non-deterministic CARLA traffic edge cases or false-stop regressions across 36 routes (e.g., `H-12` false `SAFE_STOP` on `PH:lane_conf` observed at 22–24% of leaderboard ticks). Full G5 validation before default flip is essential.

---

## Consequences

### Positive
- Every PR on `adas` is safe to merge continuously: default behavior is provably unchanged unless explicitly gated through a `Default change` / `Safety` G5 validation run.
- Provides fast, zero-cost rollback (SDLC §13): reverting a bad native module or new feature requires flipping a single versioned YAML config key back to `python` / `false`, without emergency code reverts.
- Enables immediate ROI on latency (`CPP_RUST_MIGRATION.md` Phase 1 targets GPU perception first, closing the `p99 < 45 ms` gap before touching lower-latency modules).

### Negative / Trade-offs
- Temporary dual-implementation maintenance window while both Python and native (`impl: python | native`) coexist during a migration phase.
- Requires disciplined flag retirement (SDLC Phase 8) so obsolete flags and retired Python modules do not accumulate permanent dead code.
- Adds multi-language build/CI complexity (Python + CMake/C++20 + Cargo/Rust + CUDA/TensorRT in `docker/dev.Dockerfile`).

### Risks & Mitigations
| Risk | Mitigation |
|---|---|
| Python and native implementations silently drift while both exist | Mandatory per-module parity tests in CI (G4) + rule to delete the Python implementation immediately after `native` default passes one full SIM + REAL suite. |
| Feature flag sprawl ("flag debt") makes `StackConfig` hard to reason about | SDLC Phase 8 requires deprecation notes and retiring flags once promoted to default; `configs/stack/{sim,real}.yaml` replaces long CLI `--so-opt` strings (Roadmap Stream 3 Item 4). |
| Float32/FP16 GPU non-determinism breaks strict bit-exact checks | Strict bit-identical gate applies to deterministic CPU Python baseline (`ident.py`); GPU/native ports use explicitly documented tolerance bounds (`cmp_ident.py --tol`). |

---

## Traceability

- **Requirements:** `REQ-SYS-003`, `REQ-PERF-001`, `REQ-CTL-001` (`docs/requirements/REQ_ADAS_V1.md`)
- **Safety / HARA:** `H-12`, `H-13` (`docs/safety/HARA.md`), `STM-01`, `MON-01` (`adas/safety/docs/REQUIREMENTS_TRACE.md`)
- **Related Design Docs:** `docs/process/SDLC.md` §4, §7, §12, §13; `docs/design/CPP_RUST_MIGRATION.md`; `docs/design/ROADMAP.md` (Streams 3 & 4)
- **Implementation Anchors:** `tools/parity/ident.py`, `tools/parity/cmp_ident.py`, `tools/profile_loop.py`, `adas/sim/pipeline.py` (`StackConfig`)
- **Verification / Fitness Tests:** `adas/tests/test_sdlc_gates.py`, `adas/tests/test_m6_flags.py`, `adas/tests/test_planning_integration.py` (`test_default_config_keeps_the_stack_behaviour_free`), `adas/tests/test_p6_faults.py` (`test_shield_off_is_the_default_and_logs_no_shield_columns`), `.github/workflows/adas-ci.yml`
- **SDLC Gates:** G2 (Design), G4 (CI Identity/Parity), G5 (Full Suite Before Default Flip), G6 (Release Rollback)
