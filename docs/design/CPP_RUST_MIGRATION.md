# C++ / Rust migration and repository layout

Status: **PROPOSED** (2026-12-07). Owner: adas team. Supersedes nothing; complements
`ADAS_SENSOR_ONLY_ARCHITECTURE.md` and `OPEN_SOURCE_COMPONENTS.md`.

## 1. Goals

| Goal | Metric | Today (REAL) | Target |
|---|---|---|---|
| Real-time loop | loop p99 at 20 Hz | ~75-85 ms | **< 45 ms** (stretch < 25 ms) |
| Deterministic timing | loop jitter p99 - p50 | not measured | < 5 ms |
| Production-like stack | language of the online path | Python | C++ (compute) + Rust (services) |
| No regression | parity vs Python reference | n/a | within tolerance, CARLA DS not lower |

Non-goals: rewriting evaluation, training or the CARLA bridge. They stay in Python.

## 2. Principles

1. **Strangler pattern.** Replace one module at a time. Python keeps calling it through a binding until
   the whole online path is native. Delete the Python implementation only after parity holds for one
   full SIM + REAL suite.
2. **Language by role.**
   - **C++20** for compute: perception, localization, planning, control, RSS. The automotive ecosystem
     is C++ (TensorRT, CUDA, Eigen, OSQP, acados, small_gicp, ad-rss-lib, ROS 2, Autoware).
   - **Rust (stable, edition 2021)** for services: supervisor, safety monitors, CAN, telemetry,
     bridges. Memory safety and fearless concurrency where a crash or data race is unacceptable.
   - **Python 3.12** for glue, CARLA bridge, eval, training and tooling.
3. **One data contract.** Messages are defined once (`interfaces/`) and generated for C++, Rust and
   Python. No hand-written duplicate structs.
4. **Parity first.** Every ported module ships with a parity test against the Python reference.
   Bit-exact identity is replaced by tolerance-based parity (default `atol 1e-9`, `rtol 1e-7`; looser,
   documented tolerances for float32/GPU code).
5. **Opt-in switch.** Each native module is selected by a config key (`impl: python | native`), default
   `python` until parity and CARLA checks pass, then flipped.

## 3. Target repository layout

```
FrontViewPredictiveControl/
├── README.md
├── LICENSE
├── CHANGELOG.md
├── CODEOWNERS
├── pyproject.toml                  # Python package `adas` + extras [sim,real,train,dev]
├── uv.lock
├── CMakeLists.txt                  # top-level C++ build (CMakePresets.json alongside)
├── CMakePresets.json
├── Cargo.toml                      # Rust workspace
├── Cargo.lock
├── .pre-commit-config.yaml
├── .clang-format / .clang-tidy / rustfmt.toml / ruff.toml
├── .github/
│   ├── workflows/
│   │   ├── ci-python.yml           # ruff, mypy, pytest adas/tests, parity
│   │   ├── ci-cpp.yml              # cmake build, ctest, clang-tidy, sanitizers
│   │   ├── ci-rust.yml             # fmt, clippy -D warnings, test, cargo-deny
│   │   └── release.yml
│   ├── CONTRIBUTING.md
│   └── pull_request_template.md
│
├── interfaces/                     # single source of truth for messages
│   ├── msg/                        # *.fbs (FlatBuffers) or *.msg (ROS 2)
│   └── README.md
│
├── adas/                           # Python package (reference + glue)
│   ├── core/  vehicle/  road/  perception/  localization/  prediction/
│   ├── planning/  features/  control/  arbitration/  safety/  supervisor/
│   ├── hmi/  canbus/  carla_bridge/  sim/  eval/  train/  viz/  ros/
│   ├── native/                     # thin Python wrappers that select python|native impl
│   └── tests/
│
├── cpp/                            # C++ compute libraries
│   ├── adas_core/                  # types, math, time, geometry (Eigen)
│   ├── adas_perception/            # lane_trt, pointpillars_trt, traffic_light, sync
│   ├── adas_localization/          # ekf, lidar_scan_to_map (small_gicp)
│   ├── adas_prediction/            # mtr_lite_trt, physics models
│   ├── adas_planning/              # lattice, piecewise_jerk (OSQP)
│   ├── adas_control/               # lateral_mpc (OSQP/acados), longitudinal
│   ├── adas_safety/                # rss
│   ├── adas_bindings/              # nanobind module `adas_native`
│   └── <each lib>/
│       ├── CMakeLists.txt
│       ├── include/adas/<lib>/*.hpp   # public headers only
│       ├── src/*.cpp
│       ├── test/*_test.cpp            # GoogleTest
│       └── bench/*_bench.cpp          # Google Benchmark
│
├── rust/                           # Rust services and crates
│   ├── adas-supervisor/            # statechart, health aggregation
│   ├── adas-monitors/              # runtime monitors M1-M9
│   ├── adas-canbus/                # CAN-FD frames, DBC, CRC-8, virtual bus
│   ├── adas-telemetry/             # logging, metrics, recording
│   ├── adas-bridge/                # zenoh / ROS 2 bridge to RViz and HMI
│   └── adas-py/                    # PyO3 bindings (`adas_rs`)
│
├── configs/                        # versioned runtime configs (replace long CLI flags)
│   ├── stack/sim.yaml
│   ├── stack/real.yaml
│   ├── sensors/real_car_v1.yaml    # extrinsics, rates, noise models
│   └── eval/leaderboard.yaml
│
├── models/                         # model registry (weights NOT in git)
│   ├── manifest.yaml               # name, version, URL/path, sha256, license, metrics
│   └── README.md
│
├── data/                           # dataset recipes only (data lives outside git)
│   └── recipes/*.yaml
│
├── tools/                          # dev scripts: profiling, parity, CARLA helpers
│   ├── profile_loop.py
│   ├── parity/                     # ident.py, cmp_ident.py, tolerance parity runner
│   └── carla/                      # start/restart server, map building
│
├── docker/
│   ├── dev.Dockerfile              # CUDA + TensorRT + CMake + Rust + Python
│   └── carla-client.Dockerfile
│
├── docs/
│   ├── design/                     # architecture, ADRs-style design docs
│   ├── adr/                        # NNNN-title.md decision records
│   ├── runbooks/                   # how to run SIM / REAL / training
│   └── media/
│
└── legacy/                         # frozen pre-adas system (src/, tests/, dsunet_training/, ...)
```

## 4. Naming conventions

| Item | Convention | Example |
|---|---|---|
| Python package / module | `snake_case` | `adas/localization/lidar_loc.py` |
| Python class | `PascalCase` | `LidarScanToMap` |
| C++ library dir / CMake target | `adas_<domain>` | `adas_localization` |
| C++ namespace | `adas::<domain>` | `adas::localization` |
| C++ files | `snake_case.hpp/.cpp`, test `*_test.cpp`, bench `*_bench.cpp` | `scan_to_map.hpp` |
| C++ types / functions | `PascalCase` types, `snake_case` functions, `kConstant` | `ScanToMap::align()` |
| Rust crate | `adas-<service>` (dir), `adas_<service>` (lib name) | `adas-supervisor` |
| Config files | `<scope>/<name>.yaml`, lowercase | `configs/stack/real.yaml` |
| Model ids | `<task>-<arch>-<data>-v<N>` | `lidar-det-pointpillars-carla-v1` |
| Branches | `feat/…`, `fix/…`, `perf/…`, `chore/…` | `perf/lane-trt` |
| Commits | Conventional Commits, scope = domain | `perf(perception): lane U-Net on TensorRT` |
| Design docs | `UPPER_SNAKE.md` in `docs/design/` | `CPP_RUST_MIGRATION.md` |
| ADRs | `docs/adr/NNNN-kebab-title.md` | `0003-cpp-for-compute.md` |

## 5. Module migration map

| Python module | Target | Language | Key libs | Target latency |
|---|---|---|---|---|
| `perception/lane_cam.py`, `lane_learned.py` | `adas_perception::LaneDetector` | C++ | TensorRT, CUDA, OpenCV | < 5 ms |
| `perception/pointpillars.py` | `adas_perception::PointPillars` | C++ | TensorRT (NVIDIA CUDA-PointPillars) | < 10 ms |
| `carla_bridge/sensor_only.py` light reader, `light_learned.py` | `adas_perception::TrafficLight` | C++ | TensorRT, OpenCV | < 3 ms |
| `perception/sync.py` | `adas_perception::SensorSync` | C++ | Eigen | < 1 ms |
| `localization/*` EKF, `lidar_loc.py` | `adas_localization::{Ekf, ScanToMap}` | C++ | Eigen, small_gicp | < 8 ms |
| `perception/imm.py`, tracker | `adas_perception::ImmTracker` | C++ | Eigen | < 1 ms |
| `prediction/predict.py`, `learned.py` | `adas_prediction` | C++ | TensorRT, Eigen | < 3 ms |
| `planning/lattice*`, `pjso.py` | `adas_planning` | C++ | OSQP | < 5 ms |
| `control/lateral_mpc.py`, `longitudinal.py` | `adas_control` | C++ | OSQP or acados | < 2 ms |
| `safety/rss.py` | `adas_safety::Rss` | C++ | (ad-rss-lib optional, LGPL) | < 0.5 ms |
| `supervisor/*`, `safety/monitors.py` | `adas-supervisor`, `adas-monitors` | Rust | — | < 0.2 ms |
| `canbus/*` | `adas-canbus` | Rust | socketcan, can-dbc | — |
| telemetry / `ros/live_node.py` | `adas-telemetry`, `adas-bridge` | Rust | tokio, zenoh or rclrs | off the loop |
| `carla_bridge/*` (except above), `eval/*`, `train/*`, `viz/*` | stay | Python | — | — |

## 6. Phases

| Phase | Scope | Exit criteria | Estimate |
|---|---|---|---|
| **0 Foundation** | Repo layout (section 3), `legacy/` move, pyproject extras + uv.lock, CMake + Cargo skeletons, nanobind + PyO3 hello modules, CI for 3 languages, `interfaces/` codegen, `tools/profile_loop.py` | CI green on all 3 languages; per-stage loop profile published | 2-3 days |
| **1 Perception GPU** | Lane detector and PointPillars on TensorRT C++ | Parity (IoU / box match) within tolerance; REAL loop p99 < 45 ms | 1 week |
| **2 Localization** | EKF + scan-to-map in C++ | Pose parity < 1 cm; EKF error not worse on 4 smoke routes | 3-5 days |
| **3 Planning & control** | Tracker, prediction, lattice, PJSO, MPC, RSS in C++ | Parity on all 51 identity scenarios within tolerance; DS not lower | 1-2 weeks |
| **4 Safety services** | Supervisor + monitors + CAN in Rust | Statechart table tests identical; fault-injection suite passes | 1 week |
| **5 Telemetry & bridge** | Rust telemetry, zenoh / ROS 2 bridge, out-of-process | Zero impact on loop p99 | 3-5 days |
| **6 Native runtime** (optional) | Single C++ runtime process; Python only for the CARLA bridge | REAL p99 < 25 ms; SIM/REAL DS not lower | 1-2 weeks |

## 7. Quality gates (every PR)

- Python: `ruff`, `mypy --strict` on new code, `pytest adas/tests`, identity / parity runner.
- C++: build with `-Wall -Wextra -Werror`, `clang-tidy`, `ctest`, ASan/UBSan job, benchmarks recorded.
- Rust: `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`, `cargo deny` (licenses).
- Parity: native vs Python on the identity catalogue within documented tolerance.
- CARLA: smoke on 4 non-holdout routes; full SIM + REAL suite before flipping a default to `native`.
- Licenses: MIT / BSD / Apache preferred; LGPL only dynamically linked and recorded in `models/manifest.yaml`
  or `docs/design/OPEN_SOURCE_COMPONENTS.md`; no GPL in the online path.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Float differences break bit-exact identity | Tolerance-based parity; keep Python reference until a full suite passes |
| Build complexity (CUDA, TensorRT, Rust, Python) | `docker/dev.Dockerfile`, CMake presets, pinned versions, CI caches |
| Two implementations drift | `impl` switch, parity test per module, delete Python side after flip |
| GPU memory shared with CARLA (12 GB) | TensorRT FP16 engines, single CUDA context, measure with `nvidia-smi` in CI-like smoke |
| Scope creep | One module per PR; phase exit criteria above |

## 9. First actions

1. Phase 0 together with the repository clean-up (after the current REAL programme run finishes).
2. Phase 1 next: highest payoff, removes the loop-time miss.
