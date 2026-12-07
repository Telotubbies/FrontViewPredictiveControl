# ADAS Roadmap — FrontViewPredictiveControl

**Last Updated:** 2026-12-07 | **Branch:** `adas` | **Status:** `[SIM-CARLA, not validated]` (not road-ready)

Related:
- Process & Gates: [`docs/process/SDLC.md`](../process/SDLC.md)
- Requirements & Safety: [`docs/requirements/REQ_ADAS_V1.md`](../requirements/REQ_ADAS_V1.md), [`docs/safety/HARA.md`](../safety/HARA.md), [`docs/safety/SAFETY_CASE.md`](../safety/SAFETY_CASE.md)
- Architecture & ADRs: [`docs/adr/`](../adr/), [`ADAS_SENSOR_ONLY_ARCHITECTURE.md`](ADAS_SENSOR_ONLY_ARCHITECTURE.md), [`CPP_RUST_MIGRATION.md`](CPP_RUST_MIGRATION.md)
- Latest Benchmark Report: [`docs/reports/2026-12-07-system-and-carla-smoke-benchmark.md`](../reports/2026-12-07-system-and-carla-smoke-benchmark.md)

---

## Done-Definition for `REAL` (SDLC §3)

0 collisions, 0 red-light runs, Driving Score `>= 0.9 × SIM` baseline, route completion `>= 90%`, loop `p99 < 45 ms`, all on the 36 non-holdout routes (`>= 2` seeds); 1 labelled holdout run (4 routes) at release only, no tuning after.

---

## Work Stream 1 — `REAL` Driving Quality & Safety

| # | Step | Scope | Exit Criteria | Status |
|---|---|---|---|---|
| 1 | Safety & Bug-Hunt | RSS sign/overlap fixes (Python + C++20), MPC/EKF/Behavior NaN guards, ThreadPool leak fix (22 P0/P1/P2 bugs) | 0 P0/P1 bugs; regression suite green | **DONE** (`129 passed`, `0 failed`) |
| 2 | Localization | EKF robust init/reseed, LiDAR scan-to-map (`small_gicp`), `lidar_locked` HD-map lane continuity | median `max\|e_y\| <= 0.3 m` | **DONE (smoke)** (`est_x_err p50 = 0.12–0.14 m`) |
| 3 | Lane Perception & Speed | GPU `LaneSeg` U-Net R18 (`IoU 0.813`), TF32/`channels_last`, overlapped `rig.take` + `fut_lane` | loop `p99 < 45 ms` on REAL | **IN PROGRESS** (`SAFE_STOP 0%`, `DS 0.919`; Python `p99 ~75 ms` -> needs Phase 1 TRT) |
| 4 | Multi-Lane Overtaking | Fix lane-relative `corridor_measurements` / `radar_far` / 360° `pp-surround` blind-spot filtering | Multi-lane overtaking, 0 collisions | **DONE (verified)** (`max\|e_y\| = 7.03 m`, 180 s, `0 collisions`) |
| 5 | Full 36-Route Validation | `SIM` vs `REAL` on 36 non-holdout routes (`>= 2` seeds), holdout once at release | Published table in `docs/reports/` | **NEXT** (2-route smoke `REAL DS = 0.919` vs `SIM 0.825`, 4/4 P4 PASS) |
| 6 | GPU Power & Ops | RTX 3080 Ti `P7 200W` undervolt systemd default (`scripts/gpu_profile.sh best`) | `< 200 W` under live CARLA + AI | **DONE** (`91.5 W` avg / `121.5 W` peak / `47°C` peak) |

---

## Work Stream 2 — Perception, HMI & Visualization (Tesla / Forza Grade)

| # | Component | Implementation | Status |
|---|---|---|---|
| 1 | 360° LiDAR 3D Detection | `PointPillarsDetector` (`pp-det` + `pp-surround`) + `wide-objects` | **DONE** |
| 2 | Learned Lane Segmentation | `LaneSeg` U-Net ResNet-18 (GPU FP16 + TF32) | **DONE** |
| 3 | 4-Camera Surround Rig | `adas/carla_bridge/multi_cam.py` + `adas/ros/multi_cam_panel.py` (2×2 Mosaic + BSW alerts) | **DONE (module + 22 tests)**; live CARLA stream wiring next |
| 4 | Forza 6 Dynamic Braking Line | `forza_chevron_color` in `adas/ros/scene3d.py` (Green/Yellow/Red by speed vs curve & brake dist) | **DONE** |
| 5 | Bird's-Eye `A -> B` Map | `render_route_map` in `adas/ros/panels.py` + `/adas/route_map` left-docked in RViz2 | **DONE** |
| 6 | Multi-Mode RViz2 Top-Bar | `adas/ros/cockpit_bar.py` + 4 layouts (`tesla_fsd`, `forza_racing`, `perception_debug`, `birdeye_nav`) | **DONE** |
| 7 | Foxglove Specialist Suite | `ros-jazzy-foxglove-bridge` (`ws://localhost:8765`, 24 topics) + `adas_specialist_layout.json` | **DONE** |
| 8 | Mapless Vision-First & A* 40/40 | Direct vision traffic-light/curb detection + A* route planner across all 40 routes | **PLANNED** |

---

## Work Stream 3 — Enterprise Repository & SDLC Clean-Up

| # | Item | Target | Status |
|---|---|---|---|
| 1 | Separate legacy | Move `src/`, `tests/`, `dsunet_training/`, `telemetry/`, `config/`, `main.py` to `legacy/` | **DONE** |
| 2 | Packaging & Hygiene | `pyproject.toml` (`adas` + `[sim,real,train,dev]`), `.gitignore`, `CODEOWNERS`, `.pre-commit-config.yaml`, remove ~815 MB junk & duplicate `agent/` | **DONE** |
| 3 | SDLC Governance & Docs | `docs/requirements/`, `docs/adr/0001..0004`, `docs/safety/HARA.md` & `SAFETY_CASE.md`, `docs/runbooks/`, `docs/reports/`, `CHANGELOG.md`, `FLAKY_TESTS.md` | **DONE** |
| 4 | Configs & MLOps Registry | `configs/stack/{sim,real}.yaml`, `configs/sensors/`, `configs/eval/`, `models/manifest.yaml`, `data/recipes/` | **DONE** |
| 5 | Verification Tooling & CI | `tools/parity/{ident,cmp_ident}.py`, `tools/profile_loop.py`, 3-language CI (`adas-ci.yml`, `ci-cpp.yml`, `ci-rust.yml`), `test_sdlc_gates.py` | **DONE** |
| 6 | Split large files | Refactor `sensor_only.py` (~1.2k lines) into `sensors / estimation / objects / lights` | **PLANNED** |

---

## Work Stream 4 — C++20 & Rust Migration (`CPP_RUST_MIGRATION.md`)

| Phase | Scope | Exit Criteria | Status |
|---|---|---|---|
| **0 Foundation** | `CMakeLists.txt`, `CMakePresets.json`, `Cargo.toml`, `interfaces/msg/adas_core.fbs`, `docker/`, `adas/native/` Strangler bridge | CI green, C++ `-Werror` 0 warnings, parity `atol 1e-9` | **DONE** (`CTest 3/3`, `libadas_native.so`, `max_abs_err = 0.0`) |
| **0b Core Compute & Rust** | C++20 `adas_core`, `adas_safety::Rss`, `adas_control::Longitudinal`; Rust 2021 `adas-supervisor`, `adas-monitors`, `adas-canbus`, `adas-telemetry` | Exact Python parity + std-only Rust crates | **DONE** (install local `cargo` to run Rust tests locally) |
| **1 Perception GPU (TRT)** | `adas_perception` (`lane_trt` + `pointpillars_trt` in C++20 + TensorRT FP16) | REAL CARLA loop **`p99 < 45 ms`** | **NEXT (Highest Payoff)** |
| **2 Localization** | C++20 EKF + `small_gicp` scan-to-map | Pose parity `< 1 cm` | **PLANNED** |
| **3 Planning & Control** | C++20 Lattice, PJSO, Lateral MPC (OSQP/DAQP) | 51/51 identity scenarios within tolerance | **PLANNED** |
| **4–6 Native Runtime** | PyO3/Rust safety services + single native runtime process | REAL **`p99 < 25 ms`** | **PLANNED** |

---

## Recommended Next Order of Execution

1. **Migration Phase 1 (`lane_trt` + `pointpillars_trt`):** Export `LaneSeg` and `PointPillars` to TensorRT FP16 to bring `REAL` loop `p99` from `~75 ms` down below **`< 45 ms`**.
2. **Full 36-Route Evaluation (`>= 2` seeds):** Run `SIM` vs `REAL` suite on CARLA 1.0 and publish the official Gate G5 table in `docs/reports/`.
3. **Wire 4-Camera Surround Live Stream + Refactor `sensor_only.py`:** Stream `/adas/surround_mosaic` into RViz2/Foxglove and split `sensor_only.py` below the 600-line SDLC §5 guideline.
4. **Install `cargo`/`rustc` locally & run `cargo test` + `cargo clippy -- -D warnings`** on the 4 Rust safety crates.
