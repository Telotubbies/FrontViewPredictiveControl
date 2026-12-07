<p align="center">
  <img src="docs/media/logo.png" alt="FVPC ADAS Logo" width="180" />
</p>

<h1 align="center">FrontView Predictive Control — Enterprise ADAS Stack</h1>

<p align="center">
  <strong>Full Sensor-Only ADAS / FSD-Style Autonomous Driving Stack for CARLA 1.0</strong><br/>
  Perception &bull; Localization &bull; Prediction &bull; Planning &bull; LTV MPC Control &bull; RSS Safety &bull; RViz2 &amp; Foxglove Studio
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12"/>
  <img src="https://img.shields.io/badge/C%2B%2B-20%20(-Werror)-00599C?logo=cplusplus&logoColor=white" alt="C++20"/>
  <img src="https://img.shields.io/badge/Rust-2021%20Safety%20Services-000000?logo=rust&logoColor=white" alt="Rust 2021"/>
  <img src="https://img.shields.io/badge/ROS%202-Jazzy%20%2B%20Foxglove-22314E?logo=ros&logoColor=white" alt="ROS 2 Jazzy"/>
  <img src="https://img.shields.io/badge/CARLA-1.0%20Sensor--Only-FF6F00" alt="CARLA 1.0"/>
  <img src="https://img.shields.io/badge/GPU-RTX%203080%20Ti%20(200W%20P7)-76B900?logo=nvidia&logoColor=white" alt="RTX 3080 Ti"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License"/>
</p>

> **Safety Notice (`[SIM-CARLA, not validated]`):** This repository is a research and engineering ADAS stack validated in **CARLA 1.0** only. **Nothing here is road-ready.**
> Legacy v1 MPC code is preserved in [`legacy/`](legacy/) and on branch [`legacy/frontview-v1`](../../tree/legacy/frontview-v1).

---

## System Architecture & Real-Time Data Flow

> Full formal enterprise specification (interfaces, SI frames, latency budgets, Supervisor statechart, hardware allocation):
> **[`docs/design/SYSTEM_ARCHITECTURE_AND_DATAFLOW.md`](docs/design/SYSTEM_ARCHITECTURE_AND_DATAFLOW.md)**

<p align="center">
  <img src="docs/media/architecture_diagram.png" alt="FrontViewPredictiveControl ADAS Architecture" width="100%" />
</p>

### 5-Layer Enterprise Architecture (Formal Dataflow)

```mermaid
flowchart TB
    subgraph L1["Layer 1 — Simulation & Sensor Ingress (CARLA 1.0 / --sensor-only Guard)"]
        direction LR
        SENS["RGB + 4-Cam Surround + 32-Ch LiDAR<br/>+ Radar + GNSS (5 Hz) + IMU + Wheel"]
        GUARD["LoopSession / GuardedWorld<br/>(TruthLeakError Enforcement)"]
    end

    subgraph L2["Layer 2 — Perception & Localization (GPU FP16/TF32 + Parallel Pool)"]
        direction LR
        LANE["LaneSeg U-Net R18<br/>(640x352 FP16, IoU 0.813)"]
        PP["360° PointPillars + BEV Grid<br/>+ Ego-Lane Corridor + IMM"]
        LOC["Async small_gicp (10 Hz)<br/>+ Robust EKF (GNSS Bias + ZUPT)"]
    end

    subgraph L3["Layer 3 — Prediction & Planning (20 Hz)"]
        direction LR
        PRED["MTR-lite Trajectory Predictor<br/>(ADE 1.395 m) + A* Router"]
        PLAN["Behavior FSM (Overtake/Abort/Evade)<br/>+ Frenet Lattice + Apollo PJSO QP"]
    end

    subgraph L4["Layer 4 — Control, Arbitration & Formal Safety (C++20 / Rust 2021)"]
        direction LR
        CTRL["LTV Lateral MPC (DAQP)<br/>+ Longitudinal FF/PI (C++20)"]
        SAFE["Single-Writer Arbiter + RSS Shield (C++20)<br/>+ Monitors M1-M9 & Supervisor (Rust)"]
    end

    subgraph L5["Layer 5 — Specialist HMI & SDLC Gates"]
        direction LR
        HMI["TCP:5600 -> ROS 2 Jazzy (24 Topics)<br/>RViz2 4-Mode Cockpit + Foxglove (ws:8765)"]
        CI["Bit-Identical Parity Gate (ident.py)<br/>+ CTest (-Werror) + MLOps Manifest"]
    end

    SENS --> GUARD --> LANE & PP & LOC
    LANE & PP & LOC --> PRED --> PLAN --> CTRL --> SAFE
    SAFE -->|"ActuatorCmd (delta, accel) + CAN-FD CRC-8"| GUARD
    L2 & L3 & L4 -.->|"Read-Only Telemetry + Forza 6 / Bird's-Eye A->B"| HMI
    SAFE -.->|"G4/G5 Verification"| CI
```

---

## Live ADAS Video Demos (CARLA 1.0 Closed Loop)

### Latest RViz2 Command Center — Live `REAL` Drive (Forza 6 Line + Bird's-Eye `A -> B` + 3D LiDAR)

<p align="center">
  <img src="docs/media/clips/demo_rviz_forza_latest.gif" alt="Latest RViz2 Live REAL Drive (Forza 6 + Bird's-Eye A->B)" width="85%" /><br/>
  <strong><a href="docs/media/clips/demo_rviz_forza_latest.mp4">Watch Full HD MP4 (723 KB)</a></strong> &bull;
  <a href="docs/media/screens/rviz_forza_latest.png">Full-Res Screenshot</a> &bull;
  <code>Town04_Opt</code> &bull; <code>REAL</code> Sensor-Only (<code>mean|e_y| = 0.044 m</code>, <code>31 FPS</code>)
</p>

| Highway Lane Keeping (`Town04_Opt`) | Lead Vehicle Hard Brake (`ACC / AEB`) | Crossing Pedestrian (`VRU 40 km/h`) |
| :---: | :---: | :---: |
| ![Lane Keep Demo](docs/media/clips/demo_lane_keep.gif) | ![ACC AEB Demo](docs/media/clips/demo_acc_aeb.gif) | ![VRU Crossing Demo](docs/media/clips/demo_vru_ped.gif) |
| [Full MP4](docs/media/clips/Town04_Opt_s00_ey050_v139_ey0_0p5.mp4) | [Full MP4](docs/media/clips/Town10HD_Opt_s02_ey000_v139_lead_brake.mp4) | [Full MP4](docs/media/clips/vru_ped_40_time.mp4) |

### Real Live Driving Screenshots (RViz2 FSD, LiDAR HUD & Perception)

| P8 Live FSD Layers in RViz2 (`ENGAGED`, `max\|e_y\| 0.034 m`) | LiDAR HUD with Live Detections |
| :---: | :---: |
| ![P8 Live FSD](docs/media/screens/p8_live_s25.png) | ![LiDAR HUD](docs/media/screens/hud_v8_yolo26.png) |

| M7 Live Closed-Loop Drive (`n=800`, `max\|e_y\| 0.103 m`) | RViz2 ADAS Command Center (Full Live View) |
| :---: | :---: |
| ![M7 Live Drive](docs/media/screens/m7_live_s45.png) | ![RViz Command Center](docs/media/screens/rviz_final_1203.png) |

| Real Camera LaneSeg U-Net R18 (RGB -> Prob -> Fit) | `REAL` 180s Live Drive Telemetry (`1,452 m`, `0 Collisions`) |
| :---: | :---: |
| ![LaneSeg Proof](docs/media/screens/lane_perception_proof.png) | ![REAL 180s Telemetry](docs/media/screens/foxglove_run2_summary.png) |

---

## ADAS Subsystems (`adas/`)

| Package | What It Does |
|---|---|
| `core/` & `vehicle/` & `road/` | Immutable SI data contracts, kinematic bicycle + dynamic single-track plant, arc-length curvature paths |
| `perception/` | 360° PointPillars 3D LiDAR (`pp-det`/`pp-surround`), `LaneSeg` U-Net R18 (FP16), BEV occupancy grid, Radar, IMM/CV tracker |
| `localization/` | LiDAR Scan-to-Map (`small_gicp`) + Robust Frenet/Pose EKF with GNSS bias & ZUPT |
| `prediction/` & `planning/` | MTR-lite learned predictor + IDM/CTRV, A* lane-graph router, Werling Frenet lattice, Apollo PJSO QP, tactical overtake behavior |
| `features/` & `control/` | ACC (Stop&Go), AEB, LDW/LKA, BSW/LCA, TSR, VRU caution, LTV Lateral MPC (DAQP), Longitudinal FF + PI |
| `safety/` & `supervisor/` | Runtime monitors M1–M9, RSS safety shield (Python + C++20), safety envelope, table-driven Supervisor statechart |
| `canbus/` & `hmi/` | CAN-FD frames with SAE J1850 CRC-8, deterministic fault-injection bus, DMS escalation & override detection |
| `carla_bridge/` & `eval/` | CARLA 1.0 `--sensor-only` guard (`TruthOracle`), 4-camera `SurroundCamRig`, 36+4 Leaderboard `SIM`/`REAL` evaluator |
| `viz/` & `ros/` | Live TCP:5600 bridge, Forza 6 dynamic braking chevrons, Bird's-Eye `A -> B` map, 4-mode RViz2 Top-Bar Cockpit, Foxglove Specialist suite |
| `native/` | Strangler-pattern opt-in bridge (`impl: python \| native`) to C++20 `libadas_native.so` (`atol 1e-9`) |

---

## Verified Benchmark Results (2026-12-07)

Full report: [`docs/reports/2026-12-07-system-and-carla-smoke-benchmark.md`](docs/reports/2026-12-07-system-and-carla-smoke-benchmark.md)

| Area | Metric / Evidence | Verdict |
|---|---|---|
| **CARLA 1.0 `REAL` Smoke (`Town01_s42` + `Town04_s99`)** | **DS `0.919`** (vs `SIM 0.825`), Completion **`91.9%`** (`1.655 km`), **0 collisions**, **0 red-lights**, Comfort **`96.1%`**, `SAFE_STOP 0.0%` | **4/4 P4 PASS** |
| **Multi-Lane Overtaking (`REAL` 360° `pp-surround`, 180 s)** | `3,581 ticks`, **`max\|e_y\| = 7.03 m`** (2-lane overtake), `station error RMS 0.17 m`, **`0 collisions`**, `ENGAGED` | **PASS** |
| **RTX 3080 Ti Power Profile (`P7 200W` default)** | Live CARLA + AI: **`91.5 W` avg / `121.5 W` peak / `47°C` peak** (vs 350 W stock), VRAM `8.8 / 12 GB` | **PASS** |
| **C++20 Compute & Parity (`libadas_native.so`)** | GCC 13.3 + Clang 13 ASan/UBSan (`-Wall -Wextra -Werror`, 0 warnings), **3/3 CTest**, Python parity **`max_abs_err = 0.000e+00`** | **PASS** |
| **Flags-Off Identity Gate (`tools/parity/`)** | `fingerprint = 4115aa3985130124`, `max \|diff\| = 0.000e+00` | **PASS** |
| **Surrogate Loop Latency (`tools/profile_loop.py`)** | `p50 = 2.187 ms` / **`p99 = 2.311 ms`** (`< 45.0 ms` SDLC §3 budget) | **PASS** |
| **Bug-Hunt & Regression Suite (10 suites)** | **129 passed, 3 xfailed, 0 failed** (all 22 swarm-hunted P0/P1/P2 bugs fixed) | **PASS** |

---

## Enterprise Repository Layout

```text
FrontViewPredictiveControl/
├── adas/            # Python 3.12 ADAS stack, Strangler native/ bridge, ROS 2 & Foxglove HMI, tests/
├── cpp/             # C++20 compute libs (adas_core, adas_safety, adas_control, adas_bindings)
├── rust/            # Rust 2021 safety services (adas-supervisor, adas-monitors, adas-canbus, adas-telemetry)
├── interfaces/      # Single source of truth FlatBuffers schema (msg/adas_core.fbs)
├── configs/         # Versioned stack, sensor & leaderboard YAML configs (SIM / REAL)
├── models/          # MLOps manifest.yaml (weights stored outside git in ~/fvpc_models)
├── data/            # Reproducible CARLA dataset recipes
├── tools/           # Bit-identical parity gate (ident.py / cmp_ident.py) & loop profiler
├── docker/          # dev.Dockerfile & carla-client.Dockerfile
├── docs/            # process/SDLC, requirements, adr/0001..0004, safety/HARA & SAFETY_CASE, reports, runbooks
├── scripts/         # RTX 3080 Ti 200W GPU profile & benchmark utilities
├── legacy/          # Frozen pre-ADAS v1 codebase (also preserved on branch legacy/frontview-v1)
└── CMakeLists.txt | CMakePresets.json | Cargo.toml | pyproject.toml | CODEOWNERS | CHANGELOG.md
```

---

## Quick Start

### 1. Verification & Parity (CPU, No CARLA Required)
```bash
# C++20 native build + CTest (-Wall -Wextra -Werror)
cmake --preset default && cmake --build --preset default && ctest --preset default --output-on-failure

# Python SDLC, native parity, overtaking, 4-cam & Forza/RViz suites
venv/bin/python -m pytest -c adas/pytest.ini adas/tests/test_native_parity.py adas/tests/test_sdlc_gates.py \
    adas/tests/test_overtake_safety.py adas/tests/test_multi_cam.py adas/tests/test_forza_rviz.py -q

# Flags-off bit-identical parity gate & loop profiler
venv/bin/python tools/parity/ident.py --out /tmp/a.json
venv/bin/python tools/parity/ident.py --out /tmp/b.json
venv/bin/python tools/parity/cmp_ident.py --base /tmp/a.json --cand /tmp/b.json
venv/bin/python tools/profile_loop.py --ticks 100
```

### 2. Live CARLA 1.0 `REAL` Drive with RViz2 4-Mode Cockpit or Foxglove Studio
```bash
# Terminal 1: Start Foxglove WebSocket Bridge (ws://localhost:8765) + ROS 2 live_node
bash adas/ros/start_foxglove.sh
# (or launch the 4-mode RViz2 Top-Bar Cockpit: python3 adas/ros/cockpit_bar.py)

# Terminal 2: Start CARLA 1.0 server (Low quality, offscreen)
~/carla/Carla-1.0/Carla-1.0-Linux-Shipping/CarlaUnreal.sh -RenderOffScreen -nosound -carla-rpc-port=2000 -quality-level=Low

# Terminal 3: Run REAL sensor-only overtaking stack streaming live
FVPC_FSD=1 venv/bin/python -m adas.carla_bridge.run_carla \
  --live 127.0.0.1 --map Town04_Opt --spawn 99 --seconds 180 --v-set 33.3 --npc 15 \
  --behavior --prediction --pjso --lattice --perception-health --imm-tracker --lights \
  --sensor-only --caution-after-cap --safe-stop-recover 3.0 --acc-auto-resume --lane-kappa-max 0.25 \
  --so-opt gnss-bias --so-opt long-map-lane --so-opt light-strip --so-opt ekf-robust \
  --so-opt lidar-loc --so-opt rss --so-opt pp-det --so-opt pp-surround --so-opt lane-net \
  --so-opt map-lane-change --so-opt wide-objects --so-opt parallel --so-opt async-loc --so-opt learned-pred \
  --out /tmp/real_live
```

Open **Foxglove Studio** at `https://app.foxglove.dev/?ds=foxglove-websocket&ds.url=ws://localhost:8765` and import [`adas/ros/foxglove/adas_specialist_layout.json`](adas/ros/foxglove/adas_specialist_layout.json).

### 3. GPU Power Optimization (RTX 3080 Ti — 200 W Default)
```bash
sudo bash scripts/gpu_profile.sh best    # P7: 200W, +165 MHz VF offset, 210..1740 MHz
bash scripts/gpu_profile.sh status       # Check live power/temp/clocks
```

---

## Governance & Roadmap
- **SDLC & Gates:** [`docs/process/SDLC.md`](docs/process/SDLC.md)
- **Roadmap:** [`docs/design/ROADMAP.md`](docs/design/ROADMAP.md)
- **ADRs:** [`docs/adr/0001`](docs/adr/0001-iterative-v-model-sdlc.md) &bull; [`0002`](docs/adr/0002-sensor-only-truth-boundary.md) &bull; [`0003`](docs/adr/0003-opt-in-flags-and-parity-gate.md) &bull; [`0004`](docs/adr/0004-cpp20-compute-rust-services.md)
- **Safety:** [`docs/safety/HARA.md`](docs/safety/HARA.md) &bull; [`docs/safety/SAFETY_CASE.md`](docs/safety/SAFETY_CASE.md)
