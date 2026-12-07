# ADR-0004: C++20 for Compute, Rust for Safety Services, and Strangler-Fig Migration

---

## Status

`ACCEPTED`

- **Date:** 2026-12-07
- **Owner / Approver:** Tech Lead & Safety Owner (Gate G2 per `docs/process/SDLC.md`)
- **Change Class:** `Feature (opt-in)`

---

## Context

The REAL (sensor-only) ADAS stack currently runs its entire online 20 Hz loop in Python, yielding a measured loop latency of **~75–85 ms p99** against a **< 45 ms p99** real-time requirement (50 ms tick budget, stretch target < 25 ms; `docs/process/SDLC.md` §3, `docs/design/CPP_RUST_MIGRATION.md` §1). In addition:

1. **Compute bottleneck:** Perception (`lane_learned`, `pointpillars`), localization (`ekf`, `lidar_loc`), planning (`lattice`, `pjso`), control (`lateral_mpc`, `longitudinal`), and `rss` incur Python interpreter overhead, GIL contention, and unoptimized PyTorch eager execution.
2. **VRAM constraint:** The target workstation shares a single **12 GB RTX 3080 Ti** between CARLA 1.0 and the ADAS perception/prediction stack, requiring deterministic TensorRT FP16/FP32 memory management rather than ad-hoc Python allocations.
3. **Safety service integrity:** The supervisor statechart (`adas/supervisor/`), runtime monitors M1–M9 (`adas/safety/monitors.py`), CAN-FD interface (`adas/canbus/`), and off-loop telemetry/bridges must never suffer use-after-free, null-pointer dereferences, or data races under concurrent sensor/watchdog execution.
4. **Evaluation & training continuity:** Rewriting the CARLA bridge, leaderboard scoring (`adas/eval/leaderboard.py`), or PyTorch training pipelines (`adas/train/`) in a systems language would stall iteration speed without improving online loop latency.

Doing nothing leaves the REAL stack above the 45 ms p99 budget and blocks deterministic real-time execution.

---

## Decision

We will adopt a **three-language role split** executed via an incremental **Strangler-Fig migration**:

1. **C++20 for online compute (`cpp/`):**
   - Perception (TensorRT, CUDA, OpenCV), localization (Eigen, `small_gicp`), prediction (TensorRT, Eigen), planning (OSQP), control (OSQP / acados, Eigen), and RSS (`adas_safety`).
   - Built with CMake + Ninja (`CMakePresets.json`) under `-Wall -Wextra -Werror` and exposed to Python via `libadas_native.so` (`cpp/adas_bindings/`) during the Strangler transition.
2. **Rust (stable, edition 2021) for safety & telemetry services (`rust/`):**
   - `adas-supervisor` (table-driven statechart), `adas-monitors` (M1–M9 health aggregation), `adas-canbus` (CAN-FD frames & CRC-8), and `adas-telemetry` (bounded lock-free off-loop ring buffer).
   - Compiled with `cargo clippy -- -D warnings` and `cargo fmt --check`.
3. **Python 3.12 for glue, CARLA bridge, evaluation, and training (`adas/`):**
   - `adas/carla_bridge/`, `adas/eval/`, `adas/train/`, `adas/viz/`, and `adas/native/` (thin Strangler wrappers) remain in Python.
4. **Single-source-of-truth interfaces (`interfaces/msg/adas_core.fbs`):**
   - Shared messages (`EgoState`, `LanePoly`, `Obstacle3D`, `ControlCmd`, `SafetyStatus`, `SupervisorState`) are defined once in FlatBuffers with SI units and Frenet path-frame conventions, and code-generated for C++, Rust, and Python.
5. **Strangler-Fig opt-in & tolerance-based parity:**
   - Every native module is gated by a config switch (`native.<module>: python | native` in `configs/stack/*.yaml`), **defaulting to `python`**.
   - Bit-exact identity is replaced across language boundaries by **tolerance-based parity** against the Python reference: default **`atol = 1e-9, rtol = 1e-7`** for double-precision CPU math (e.g., RSS, longitudinal controller), with documented looser tolerances for float32/GPU perception kernels.
   - A default is flipped to `native` only after unit tests, parity tests, and CARLA G5 validation pass.

**Explicitly forbidden:**
- Hand-writing duplicate cross-language message structs outside `interfaces/`.
- Flipping any `native:` switch to `native` without a passing parity test and G5 CARLA check.
- Introducing GPL/AGPL dependencies into the online C++/Rust/Python path (SDLC §10).

---

## Design Principles Applied

| Principle | How It Is Applied Here | Why It Matters for FrontViewPredictiveControl |
|---|---|---|
| **Separation of Concerns (Language by Role)** | C++20 owns numerical/GPU compute; Rust owns stateful safety/bus services; Python owns simulation glue & eval | Matches each domain to the ecosystem with best-in-class libraries (TensorRT/Eigen/OSQP vs Rust borrow checker vs CARLA Python API) |
| **Strangler-Fig Pattern** | `adas/native/` dispatches `impl: python \| native` per module with `python` as default | Allows one module per PR to migrate safely without big-bang rewrites or breaking the working Python reference |
| **Single Source of Truth** | `interfaces/msg/adas_core.fbs` generates C++, Rust, and Python bindings | Eliminates struct drift, unit mismatches, and sign-convention bugs between compute and safety layers |
| **Tolerance-Based Equivalence** | Parity suite compares C++/Rust outputs against Python reference within `atol=1e-9, rtol=1e-7` | Prevents false failures from FMA/compiler optimizations while catching real algorithmic regressions |

---

## Alternatives Considered

1. **Alternative A — Stay in Pure Python with Cython / Numba:**
   - *Summary:* Keep the entire online loop in Python and accelerate hot loops with Numba/Cython and PyTorch `torch.compile`.
   - *Why rejected:* Does not eliminate Python GIL contention, lacks native TensorRT/OSQP/small_gicp C++ ecosystem integration, and provides no compile-time memory/concurrency guarantees for safety services.
2. **Alternative B — All-C++20 (Compute + Supervisor + CAN + Telemetry):**
   - *Summary:* Implement the entire online stack, including supervisor statechart, monitors, and CAN-FD handling, in C++20.
   - *Why rejected:* C++20 lacks compile-time data-race and memory-safety guarantees; safety monitors and CAN parsers are high-risk targets for undefined behavior and buffer overflows.
3. **Alternative C — All-Rust (Including Perception & MPC Compute):**
   - *Summary:* Write TensorRT inference, point-cloud alignment, and QP solvers in Rust.
   - *Why rejected:* Automotive perception and control libraries (NVIDIA TensorRT, CUDA-PointPillars, `small_gicp`, OSQP, acados, `ad-rss-lib`) are C++-first; wrapping all of them in Rust FFI would add maintenance overhead without latency gains.

---

## Consequences

### Positive
- Enables hitting the **< 45 ms p99** (stretch < 25 ms) 20 Hz real-time budget by removing Python overhead from perception, localization, planning, and control.
- Isolates memory-safety and concurrency risks in Rust crates (`adas-supervisor`, `adas-monitors`, `adas-canbus`, `adas-telemetry`).
- Preserves fast Python iteration for CARLA evaluation, training, and parity verification.

### Negative / Trade-offs
- Increases build and CI complexity across three toolchains (CMake/C++20, Cargo/Rust, Python 3.12), mitigated by `docker/dev.Dockerfile`, `CMakePresets.json`, and dedicated CI workflows (`ci-cpp.yml`, `ci-rust.yml`).
- Requires maintaining thin FFI/ctypes/PyO3 bindings (`adas/native/`) until the optional single-process native runtime (Phase 6).

### Risks & Mitigations
| Risk | Mitigation |
|---|---|
| Python and native implementations drift over time | `impl: python \| native` switch + automated `test_native_parity.py` on every PR; delete Python impl only after full SIM + REAL G5 pass |
| Floating-point differences break bit-exact checks | Tolerance-based parity (`atol=1e-9, rtol=1e-7` for CPU f64; documented tolerances for GPU f32) |
| Build environment divergence across developers and CI | Reproducible `docker/dev.Dockerfile` and pinned CI workflows (`.github/workflows/ci-cpp.yml`, `ci-rust.yml`) |
| GPU OOM on 12 GB RTX 3080 Ti with CARLA | Single CUDA context, TensorRT FP16 engines, and `nvidia-smi` budget checks |

---

## Traceability

- **Requirements:** `REQ-PERF-001`, `REQ-SYS-001`, `REQ-SAF-001` (`docs/requirements/REQ_ADAS_V1.md`)
- **Safety / HARA:** `docs/safety/HARA.md`, `docs/safety/SAFETY_CASE.md`
- **Related Design Docs:** `docs/design/CPP_RUST_MIGRATION.md`, `docs/process/SDLC.md`, `docs/adr/0003-opt-in-flags-and-parity-gate.md`
- **Implementation Anchors:** `CMakeLists.txt`, `CMakePresets.json`, `Cargo.toml`, `cpp/`, `rust/`, `adas/native/`, `interfaces/msg/adas_core.fbs`, `configs/stack/*.yaml`
- **Verification / Fitness Tests:** `ctest --preset default`, `cargo test`, `pytest adas/tests/test_native_parity.py`, `.github/workflows/ci-cpp.yml`, `.github/workflows/ci-rust.yml`
- **SDLC Gates:** G2 (Design Review), G3 (Code Review), G4 (CI Verification), G5 (CARLA Validation)
