# System Architecture and Real-Time Data Flow Specification

| Document Field | Value |
|---|---|
| **Document ID** | `ARCH-ADAS-001` |
| **Version** | `0.3.0` |
| **Date** | `2026-12-07` |
| **Status** | `ADOPTED` (`[SIM-CARLA, not validated]` — not road-ready) |
| **Reference Standards** | ISO 26262 (guidance), ISO 21448 SOTIF, ISO/SAE 21434, UL 4600, ASPICE |
| **Traceability** | [`SDLC.md`](../process/SDLC.md), [`REQ_ADAS_V1.md`](../requirements/REQ_ADAS_V1.md), [`ADR-0001..0004`](../adr/), [`HARA.md`](../safety/HARA.md), [`SAFETY_CASE.md`](../safety/SAFETY_CASE.md) |

---

## 1. Architectural Principles and System Boundaries

The **FrontView Predictive Control (`adas`)** platform implements a deterministic, sensor-only autonomous driving stack engineered under four formal architectural invariants:

1. **Strict Sensor-Only Truth Boundary (Hexagonal / Ports-and-Adapters Pattern — `ADR-0002`):**
   Online execution in `REAL` mode (`--sensor-only`) is strictly isolated behind `LoopSession` and `GuardedWorld`. Simulator ground truth is encapsulated inside `TruthOracle` and restricted exclusively to offline evaluation, training label generation, and scenario actuation. Any attempt by the online control stack to access simulator truth raises `TruthLeakError`.
2. **Polyglot Execution by Role (`ADR-0004`):**
   - **C++20 (`cpp/`, `-Wall -Wextra -Werror`):** Deterministic, low-latency numerical compute (`adas_core`, `adas_safety::Rss`, `adas_control::Longitudinal`, and Phase 1 TensorRT inference), exposed via C-ABI `libadas_native.so`.
   - **Rust 2021 (`rust/`, std-only):** Memory-safe, data-race-free safety services (`adas-supervisor`, `adas-monitors`, `adas-canbus`, lock-free SPSC `adas-telemetry`).
   - **Python 3.12 (`adas/`):** Reference implementation, orchestration, CARLA 1.0 bridge, MLOps training, and verification suites.
3. **Strangler-Fig Migration with Parity Verification (`ADR-0003`):**
   Every native module is opt-in behind `adas/native/` (`impl: python | native`, default `python`) and gated by tolerance parity (`atol = 1e-9, rtol = 1e-7`) plus flags-off bit-identical identity (`tools/parity/ident.py` + `cmp_ident.py`).
4. **Canonical Single Data Contract (`interfaces/msg/adas_core.fbs`):**
   All cross-language messages adhere to SI units (m, m/s, m/s², rad, rad/s, s) and explicit coordinate conventions: CARLA ego frame (`x` forward, `y` right, `z` up), Frenet path frame (`s` arc-length forward, `l`/`e_y` lateral right-positive), and ROS 2 visualization frame (ENU, `y` left-positive).

---

## 2. Layered Enterprise System Architecture

```mermaid
flowchart TB
    subgraph L1["Layer 1 — Simulation, Sensors & Hardware Ingress (CARLA 1.0 / RTX 3080 Ti 200W)"]
        direction LR
        CAM["Front RGB & 4-Cam Surround Rig<br/>1280x720 / 640x360 @ 20 Hz"]
        LID["32-Ch Ray-Cast LiDAR<br/>600k pts/s, 80 m @ 20 Hz"]
        RAD["Front Automotive Radar<br/>Range + Radial Velocity @ 20 Hz"]
        INERT["GNSS (5 Hz) + IMU (20 Hz)<br/>+ Wheel Speed Encoder"]
        GUARD["--sensor-only Guard<br/>LoopSession / GuardedWorld"]
        ORACLE["TruthOracle (Isolated)<br/>Eval Metrics & Offline Labels Only"]
    end

    subgraph L2["Layer 2 — Perception & Localization (GPU FP16/TF32 + Parallel Pool)"]
        direction LR
        LSEG["LaneSeg U-Net R18 (FP16/TF32)<br/>640x352 -> Ridge Poly Fit (IoU 0.813)"]
        PP["360° PointPillars 3D Detector<br/>4-Sector Batch + Wide-Objects Filter"]
        BEV["BEV Log-Odds Occupancy Grid<br/>0.2 m Resolution (LiDAR + Radar)"]
        LIGHT["Traffic-Light Strip Reader<br/>Haze-Robust ROI Classifier"]
        LOC["LiDAR Scan-to-Map (small_gicp 10 Hz)<br/>+ Robust Pose EKF (GNSS Bias + ZUPT)"]
        TRK["Lane-Relative Corridor + IMM Tracker<br/>(CV + CTRV/EKF, Hungarian Assoc.)"]
    end

    subgraph L3["Layer 3 — Prediction, Tactical & Trajectory Planning (20 Hz)"]
        direction LR
        PRED["Multi-Modal Trajectory Predictor<br/>MTR-lite (ADE 1.395 m) / IDM + CTRV"]
        ROUTE["A* Lane-Graph Router<br/>Per-Edge Length & Lane-Change Rules"]
        BEH["Tactical Behavior FSM<br/>KEEP / PREPARE_LC / LC / ABORT / EVADE"]
        LAT["Werling Frenet Lattice Planner<br/>+ Apollo Piecewise-Jerk QP (OSQP)"]
        FEAT["ADAS Features<br/>ACC Stop&Go / AEB / VRU / TSR / BSW"]
    end

    subgraph L4["Layer 4 — Control, Arbitration & Formal Safety Envelope (C++20 / Rust)"]
        direction LR
        MPC["LTV Lateral MPC (DAQP)<br/>+ Pure Pursuit / Stanley Fallback"]
        LON["Longitudinal Controller<br/>Resistance FF + PI Anti-Windup (C++20)"]
        ARB["Single-Writer Control Arbiter<br/>Priority Arbitration + Rate Clamps"]
        RSS["Formal RSS Safety Shield (C++20)<br/>Lon/Lat Proper Response (atol 1e-9)"]
        MON["Runtime Monitors M1-M9 (Rust)<br/>NIS / Plausibility / Deadline Watchdog"]
        SUP["Supervisor Statechart (Rust)<br/>INIT -> ENGAGED -> DEGRADED -> MRM -> SAFE_STOP"]
        CAN["CAN-FD Virtual Bus (Rust)<br/>SAE J1850 CRC-8 + Fault Injection"]
    end

    subgraph L5["Layer 5 — Specialist HMI, Telemetry & SDLC Verification"]
        direction LR
        LINK["Non-Blocking Live Link<br/>TCP 127.0.0.1:5600 (Binary + JSON)"]
        ROS["ROS 2 Jazzy live_node<br/>24 Topics (/adas/*, /tf)"]
        RVIZ["RViz2 4-Mode Top-Bar Cockpit<br/>Forza 6 Line + Bird's-Eye A->B"]
        FG["Foxglove Studio WebSocket<br/>ws://localhost:8765 (11 Panels)"]
        GATE["SDLC G4/G5 Verification<br/>Parity Gate / CTest / Pytest / MLOps"]
    end

    CAM & LID & RAD & INERT --> GUARD
    GUARD --> LSEG & PP & BEV & LIGHT & LOC
    PP & BEV & RAD --> TRK
    LSEG & LOC --> BEH
    TRK --> PRED & FEAT
    PRED & ROUTE & FEAT --> BEH --> LAT
    LAT --> MPC & LON
    MPC & LON --> ARB --> RSS --> CAN --> GUARD
    MON --> SUP --> ARB
    L2 & L3 & L4 -.->|"Read-Only Telemetry"| LINK --> ROS --> RVIZ & FG
    ORACLE -.->|"Offline Eval Only"| GATE
```

---

## 3. End-to-End 20 Hz Real-Time Tick Data Flow (`dt = 50 ms`)

The synchronous 20 Hz online loop overlaps I/O wait (`rig.take`) with GPU lane inference (`fut_lane`) and executes LiDAR scan-to-map localization asynchronously at 10 Hz (`async-loc`) to minimize critical-path latency.

```mermaid
sequenceDiagram
    autonumber
    participant CARLA as CARLA 1.0 World (20 Hz)
    participant EKF as Pose EKF + Async GICP
    participant PERC as GPU Perception Pool (TF32/FP16)
    participant PLAN as Lattice + Behavior + MPC
    participant SAFE as Monitors M1-M9 + Supervisor + RSS
    participant HMI as ROS 2 / RViz2 / Foxglove

    CARLA->>EKF: Frame k: IMU (r_m, a_m), Wheel (v_w), GNSS (5 Hz)
    EKF->>EKF: ZUPT + EKF Predict + Speed/GNSS Update -> HD-Map Prior
    par Overlapped Sensor Wait & Lane Inference
        EKF->>PERC: Submit fut_lane(frame, prior) [LaneSeg U-Net R18]
        CARLA->>PERC: rig.take(frame) -> RGB + LiDAR + Radar
    end
    PERC->>PERC: LiDAR Motion Deskew (if enabled)
    par Parallel 3D Detection & 10 Hz Async Localization
        PERC->>PERC: fut_det: 360° PointPillars + Wide-Objects Corridor (ego_l-relative)
        PERC-->>EKF: Async small_gicp Scan-to-Map (delayed innovation fusion)
    end
    PERC->>PLAN: Confirmed IMM Tracks (actors), LaneEstimate (or lidar_locked prior), Signals
    PLAN->>PLAN: MTR-lite Prediction -> Behavior FSM -> Frenet Lattice + PJSO QP
    PLAN->>PLAN: LTV Lateral MPC + Longitudinal FF/PI -> Candidate ActuatorCmd
    PLAN->>SAFE: WorldObs + Candidate ActuatorCmd
    SAFE->>SAFE: Evaluate Monitors M1-M9 -> Supervisor Statechart -> Arbiter
    SAFE->>SAFE: Formal RSS Proper Response (Lon/Lat Safe Distance Clamp)
    SAFE->>CARLA: Apply Final Control (steer, throttle, brake, lights) -> ls.tick()
    SAFE-->>HMI: Async TCP:5600 -> ROS 2 (/adas/plan Forza 6, /adas/route_map, /adas/lidar)
```

---

## 4. Formal Interface and Data Contract Matrix

| Interface / Stage | Producer -> Consumer | Contract / Type | Frame & Units | Rate | Latency Target |
|---|---|---|---|---:|---:|
| **Raw Sensor Bundle** | `SensorOnlyRig` -> `Perception` | `SensorFrame` (`rgb`, `lidar`, `radar`, `imu`, `gnss`) | CARLA Ego (`x` fwd, `y` right, `z` up); SI | 20 Hz (GNSS 5 Hz) | `< 15 ms` I/O |
| **4-Cam Surround** | `SurroundCamRig` -> `multi_cam_panel` | `SurroundFrame` (`front`, `rear`, `left_repeater`, `right_repeater`) | RGB `uint8` + `4×4` SE(3) | 20 Hz | `< 5 ms` mosaic |
| **Lane Estimate** | `LaneEye` (`LaneSeg`) -> `EKF` / `Stack` | `LaneEstimate` (`e_y`, `e_psi`, `kappa`, `width`, `conf`) | Frenet Path (`m`, `rad`, `1/m`) | 20 Hz | `< 5 ms` (TRT) |
| **3D Perceived Objects** | `PointPillars` + `ObjectTracker` -> `Prediction` | `tuple[ActorTruth, ...]` (`s_rear`, `l`, `v`, `v_l`, `length`, `width`) | Frenet Path (`m`, `m/s`), ego-lane relative | 20 Hz | `< 10 ms` (TRT) |
| **Localized Pose** | `PoseEkf` + `LidarScanToMap` -> `Planning` | `PlantState` (`x`, `y`, `psi`, `v`, `r`, `delta`, `a`) + `P` cov | World (`m`, `rad`, `m/s`) | 20 Hz (GICP 10 Hz) | `< 8 ms` async |
| **Planned Trajectory** | `Behavior` + `Lattice` + `PJSO` -> `Control` | `PlanRef` (`e_y_ref`, `v_ref`, `a_ref`, `kappa_preview`) | Frenet Path (SI) | 20 Hz | `< 5 ms` |
| **Actuator Command** | `MPC` + `Lon` -> `Arbiter` -> `RSS` | `ActuatorCmd` (`delta [rad]`, `accel [m/s²]`, `hand_brake`, `indicator`) | Vehicle SI | 20 Hz | `< 2.5 ms` |
| **Safety Health** | `Monitors M1-M9` -> `Supervisor` | `HealthStatus` (`ok`, `degraded`, `fatal`, `reasons[]`) | Bitmask / Enum (Rust) | 20 Hz | `< 0.2 ms` |
| **CAN-FD Frame** | `Arbiter` -> `VirtualCanBus` | `ADAS_CMD (0x101)`, `VEH_STATE (0x102)`, `ECU_DIAG (0x103)` | Big-endian + SAE J1850 CRC-8 | 20 Hz | `< 0.1 ms` |
| **Live HMI Stream** | `LiveSender` -> `live_node` -> `Foxglove/RViz2` | Binary header + JPEG + LiDAR float32 -> 24 ROS 2 topics | ROS ENU (`y` left) | 20 Hz (Map 5 Hz) | Off-loop |

---

## 5. Safety Supervisor Statechart and Fault Containment

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> STANDBY : Health OK & Sensors Ready
    STANDBY --> ENGAGED : Driver Engage & All Gates Pass
    ENGAGED --> DEGRADED : Soft Fault (e.g. M3 Lane / M9 NIS Warn)
    DEGRADED --> ENGAGED : Fault Cleared (Hysteresis Hold)
    ENGAGED --> MRM : Severe Fault / Takeover Timeout
    DEGRADED --> MRM : Persistent Degradation / Escalation
    MRM --> SAFE_STOP : Vehicle Stationary (v < 0.1 m/s)
    SAFE_STOP --> STANDBY : Safe-Stop Recovery (Opt-In) & Health OK
    ENGAGED --> STANDBY : Driver Steering/Brake Override
    ENGAGED --> FAULT : Critical Fatal Latch (M1-M9 / CAN CRC)
    DEGRADED --> FAULT : Critical Fatal Latch
    MRM --> FAULT : Critical Fatal Latch
    FAULT --> SHUTDOWN : Safe Actuation Zeroed
```

- **Monitors M1–M9 (`adas/safety/monitors.py`, `rust/adas-monitors`):** Continuously verify sensor freshness, lane curvature plausibility (`|kappa| <= 0.25 1/m`), localization consistency (`chi2.ppf(0.999, dof)` NIS), control solve deadlines, and fail-safe rejection of any non-finite (`NaN`/`Inf`) input.
- **Formal RSS Shield (`adas/safety/rss.py`, `cpp/adas_safety/src/rss.cpp`):** Enforces minimum longitudinal safe distance $d_{\text{lon,min}}$ and lateral safe distance $d_{\text{lat,min}}$ (including overlapping-vehicle checks and signed ego/object closing velocities) as the final barrier prior to vehicle actuation.

---

## 6. Compute, Memory, and Power Allocation

| Resource | Target Hardware | Measured Allocation (`REAL` Live CARLA 1.0) | Governance Limit |
|---|---|---|---|
| **GPU Power** | NVIDIA GeForce RTX 3080 Ti (12 GB) | **`91.5 W` avg / `121.5 W` peak** (`P7` 200 W systemd profile) | `<= 200 W` |
| **GPU Thermal** | Air-cooled | **`41.6 °C` avg / `47 °C` peak** | `<= 83 °C` |
| **GPU VRAM** | 12,288 MiB GDDR6X | `7,084 MiB` avg / **`8,798 MiB` peak** (CARLA + PointPillars + LaneSeg + MTR-lite) | `< 11,500 MiB` |
| **CPU Threads** | Intel Core i5-13500 (14C / 20T) | Main loop + 3-worker `ThreadPoolExecutor` (`perc`: lane, det, async GICP) + OSQP/DAQP | Surrogate `p99 = 2.31 ms` |
| **End-to-End Loop** | 20 Hz Synchronous Tick (`50 ms` period) | Surrogate `p99 = 2.31 ms` (**PASS**); CARLA `REAL` Python `p99 ~75 ms` (Phase 1 TRT target `< 45 ms`) | `< 45.0 ms` (SDLC §3) |
