# FrontView Predictive Control — ADAS / FSD-style stack

> Branch `adas`: experimental FSD-style stack in [`adas/`](adas/), built on top of the original
> CARLA MPC lane-keeping project (documented further down, [Original system](#original-system-carla-mpc-lane-keeping-src)).

The `adas/` package is a full driving stack for CARLA 1.0: perception → prediction → planning → control → safety → HMI. It is built
from classical math (MPC, LQR, EKF/IMM, lattice and piecewise-jerk QPs, RANSAC, occupancy grids) plus pretrained
models used exactly as shipped (YOLO26n detector, a monocular depth model). Nothing is trained, fine-tuned or
learned end-to-end.

Every feature is **opt-in behind a flag**. With all flags off the stack reproduces the baseline bit-for-bit
(identity check: 51/51 runs, no differing columns).

Status tags used in the code: `[SIM-SURROGATE]` = runs against the surrogate plant only, `[SIM-CARLA, not validated]` =
runs in CARLA but has no real-vehicle validation. **None of this is road-ready.**

## Demo media

Screenshots (`docs/media/screens/`):

| | |
|---|---|
| ![P8 live, FSD layers](docs/media/screens/p8_live_s25.png) | ![HUD v8 with YOLO26](docs/media/screens/hud_v8_yolo26.png) |
| P8 live drive in RViz (ENGAGED, max \|e_y\| 0.034 m) | LiDAR HUD with YOLO26n detections |
| ![M7 live](docs/media/screens/m7_live_s45.png) | ![RViz command center](docs/media/screens/rviz_final_1203.png) |
| M7 live drive (n=800 ticks, max \|e_y\| 0.103 m) | RViz command center (first full live smoke) |

More screenshots: [p8_live_s45](docs/media/screens/p8_live_s45.png),
[p8_offline_layers](docs/media/screens/p8_offline_layers.png), [m7_live_s25](docs/media/screens/m7_live_s25.png),
[hud_v6](docs/media/screens/hud_v6.png), [hud_v7](docs/media/screens/hud_v7.png),
[rviz_live](docs/media/screens/rviz_live_1203.png), [rviz_v2_first_live](docs/media/screens/rviz_v2_first_live_1203.png),
[rviz_pca (PC B → PC A view)](docs/media/screens/rviz_pca_1203.png).

Video clips (`docs/media/clips/`, CARLA closed loop):

| Clip | Scenario |
|---|---|
| [Town04_Opt_s00_ey050_v139_ey0_0p5.mp4](docs/media/clips/Town04_Opt_s00_ey050_v139_ey0_0p5.mp4) | Lane keeping from a 0.5 m initial offset at 13.9 m/s |
| [Town10HD_Opt_s02_ey000_v139_npc5.mp4](docs/media/clips/Town10HD_Opt_s02_ey000_v139_npc5.mp4) | Town10 with 5 NPC vehicles |
| [Town10HD_Opt_s02_ey000_v139_lead_brake.mp4](docs/media/clips/Town10HD_Opt_s02_ey000_v139_lead_brake.mp4) | Lead vehicle hard-brakes (ACC/AEB) |
| [vru_ped_40_time.mp4](docs/media/clips/vru_ped_40_time.mp4) | Crossing pedestrian, 40 km/h |
| [vru_ped_vis_40_time.mp4](docs/media/clips/vru_ped_vis_40_time.mp4) / [vru_ped_vis_60_time.mp4](docs/media/clips/vru_ped_vis_60_time.mp4) | Pedestrian with late visibility, 40 / 60 km/h |
| [vru_cyc_20_time.mp4](docs/media/clips/vru_cyc_20_time.mp4) | Crossing cyclist, 20 km/h |
| [vru_cyc_40_collision.mp4](docs/media/clips/vru_cyc_40_collision.mp4) / [vru_cyc_60_collision.mp4](docs/media/clips/vru_cyc_60_collision.mp4) | Crossing cyclist, 40 / 60 km/h — **collision cases** (kept as known failures) |

## Systems

| Package | What it does |
|---|---|
| `core/` | Immutable data contracts shared by all modules; small numeric helpers |
| `vehicle/` | Kinematic bicycle + exact-ZOH lateral error model (controller side); dynamic single-track surrogate plant with deliberate model mismatch |
| `road/` | Arc-length reference paths from curvature segments, track generators, curvature-map views for MPC preview and curve speed |
| `perception/` | YOLO26n 2D detection (ONNX/TensorRT/Ultralytics, lazy) lifted to 3D; monocular depth → ground RANSAC → log-odds occupancy grid (0.2 m); classical camera lane markings; traffic-light colour; CV tracker and IMM (CV + CTRV/EKF) with Mahalanobis gating + Hungarian association |
| `localization/` | Frenet-frame EKF, offline replay fixtures and acceptance scoring |
| `prediction/` | Multi-modal trajectories: lane-following with IDM speed + CTRV free motion; constant velocity for pedestrians |
| `planning/` | A* route over a lane graph; Werling Frenet lattice planner; Apollo-style piecewise-jerk QPs (OSQP) for path and speed; tactical behaviour (keep / lane change / abort / evade) with quintic lane-change references; stop at red/yellow lights; jurisdiction rules |
| `features/` | ACC (constant time gap, Stop&Go), AEB (required deceleration, staged), LDW/LKA (TLC), BSW/LCA, TSR, speed planner (curve cap + braking envelope + jerk limit), in-path target selection, VRU caution cap |
| `control/` | LTV lateral MPC (dense QP, DAQP), discrete LQR oracle, geometric fallbacks (pure pursuit / Stanley), longitudinal FF + PI with anti-windup |
| `arbitration/` | Single-writer control arbiter |
| `safety/` | Runtime monitors M1–M9 → health; safety envelope clamps; perception-health monitors; traffic-light plausibility; hybrid AI-control safety shield with shadow evaluator |
| `supervisor/` | Statechart (table is data) driven by health + driver + vehicle guards: ENGAGED / degraded / SAFE_STOP … |
| `hmi/` | Instrument-cluster view, DMS escalation, steering-torque override detection, rule-status view |
| `canbus/` | DBC-style CAN-FD frames with CRC-8, deterministic virtual bus with fault injection |
| `compliance/` | Regulatory-style post-run checks over a log |
| `sim/` | Shared per-tick pipeline (used by the surrogate and CARLA), closed-loop runner, scenario catalogue, fault-injection suite, comfort/tracking metrics, digital-twin hook |
| `carla_bridge/` | CARLA 1.0 world adapter, sensor rig, route adapter, lights, closed-loop runner `run_carla`, case × map campaign |
| `eval/` | Truth collection, perception accuracy (P1–P3), 30+ route suite (P4), Leaderboard-style A/B/C scoring (P7) |
| `viz/` | Camera overlay, Rerun export, FSD layer packing, live TCP link to ROS |
| `ros/` | ROS 2 live node + RViz command center: 3D scene markers, HUD gauges, panels, digital-twin panels, warning sounds |

Design documents: [`docs/project_design/`](docs/project_design/) (requirements, algorithms, state/control, perception,
localization, model card). Roadmap and plans: [`docs/superpowers/plans/`](docs/superpowers/plans/). Safety
traceability and HARA draft: [`safety/docs/`](adas/safety/docs/).

## Results (CARLA 1.0, quality Low, measured 2026-12-04)

Acceptance numbers were never relaxed; a miss is reported as a miss.

| Area | Result | Verdict |
|---|---|---|
| Unit/integration tests | 1180 passed, 1 skipped, 1 xfailed | PASS |
| Baseline identity (flags off) | 51/51 runs, no differing columns | PASS |
| Jerk matrix (M7) | 90/90 runs, 180/180 gates | PASS |
| Live lane keeping | M7 max \|e_y\| 0.103 m (n=800); P8 max \|e_y\| 0.034 m | PASS |
| Latency (RTX 3080 Ti, CARLA running) | YOLO26n TRT p50/p99 2.77/3.77 ms; depth 5.17/5.79 ms | PASS |
| Detection recall | 0.667 | MISS |
| Depth AbsRel / BEV RMSE | 0.213; 3.51 m @20 m, 26.5 m @50 m (oracle-segmentation assisted) | MISS |
| Lane error | 0.84 m (ego lane 0.872 m); adjacent lanes / stop lines not implemented | MISS |
| Prediction ADE/FDE | 3.08 / 4.79 m | MISS |
| Tracking ID switches | 1.35 per 100 m | MISS |
| Occupancy false-free | 0 % (oracle-segmentation assisted) | PASS |
| Driving Score A / B / C | 0.366 / 0.351 / 0.394; red-light runs 0; B had 1 collision | P7 PASS, P4 completion MISS |

Known problems (next work):
1. **Standstill deadlock** on 13 routes: the VRU-caution feed-forward (`features/vru_caution.py`) is applied
   before the lattice speed cap (`sim/pipeline.py`), and `speed_planner` then clamps `v_ref` to 0.
2. **Weak classical lane perception** drives SAFE_STOP on 22–24 % of ticks and the low route completion.

## Running

```bash
# tests (CPU only)
python -m pytest adas/tests -p no:cacheprovider -q -o addopts=

# CARLA server (separate shell)
./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000 -quality-level=Low

# one closed-loop drive; all features are opt-in flags
python -m adas.carla_bridge.run_carla --map Town04_Opt --seconds 60 --lattice --perception-health \
    --object-source ai --ai-model models/yolo26n.engine --camera control --out runs/demo

# Leaderboard-style A/B/C suite
python -m adas.eval.leaderboard run --routes adas/eval/routes_v1.json --out runs/lb

# live RViz command center: PC B runs CARLA + live node, PC A views
bash adas/ros/pc_b_run.sh      # see also start_rviz.sh / pc_a_view.sh
```

`run_carla --help` lists all flags. Model weights and engines are not in git; put them in `models/`.

---

## Original system: CARLA MPC lane keeping (`src/`)

![CARLA](https://img.shields.io/badge/CARLA-0.9.16-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![CasADi](https://img.shields.io/badge/CasADi-IPOPT-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

**Front-view camera lane detection + Model Predictive Control (MPC) for lane-keeping and ADAS in CARLA 0.9.16.**

The system fuses a deep neural network lane segmentation (DSUNet) with a classical Kinematic Bicycle MPC controller. A Bird's Eye View (BEV) perspective transform connects the two, giving the MPC accurate, geometry-consistent lane references extracted purely from a forward-facing RGB camera.

---

### Live Demo

**ADAS Dashboard — latest run (2026-03-03)**

![Dashboard Demo](docs/assets/dashboard_demo.gif)

**BEV Lane Detection Pipeline — step-by-step processing**

![Pipeline Steps](docs/assets/pipeline_steps.gif)

**BEV Lane Tracking across 5 frames**

![BEV Pipeline](docs/assets/bev_pipeline.gif)

---

### Overview

| Component | Technology |
|-----------|-----------|
| Lane segmentation | DSUNet (Depthwise Separable U-Net) |
| BEV transform | OpenCV perspective warp |
| Lane fitting | Sliding window + 2nd-order polynomial |
| Lateral control | Kinematic Bicycle MPC (CasADi / IPOPT) |
| Fallback control | Pure Pursuit |
| Safety layer | Stuck recovery + safety override |
| Dashboard | PyQt5 real-time GUI |
| Simulator | CARLA 0.9.16 |

---

### Features

- **End-to-end front-view pipeline** — RGB camera → lane mask → BEV → polynomial → MPC → steering/throttle
- **DSUNet** — 5.16× lighter and 1.61× faster than standard U-Net with comparable accuracy
- **Adaptive MPC horizon** — dynamically adjusts from N=8 (sharp curves) to N=12 (straights/high speed)
- **Weight-adaptive cost function** — cross-track error weight increases in curves and at high speed
- **BEV perspective warp** — 640×640 Bird's Eye View with extended horizon (lookahead ~50 m)
- **Sliding-window lane fitting** — histogram + bidirectional window search with Kalman smoothing
- **Pure Pursuit fallback** — activates when MPC confidence is low or solver fails
- **ADAS v2 suite** — lane change, multi-lane tracking, mode selector, metrics recorder
- **Real-time Qt dashboard** — live lane overlay, MPC trajectory, diagnostics, logging panel
- **GPU-accelerated BEV** — optional CUDA tensor-based perspective transform

---

### Tech Stack

| Component | Version |
|-----------|---------|
| Python | 3.10+ |
| PyTorch | 2.x |
| CasADi | 3.6+ |
| IPOPT | ≥ 3.14 (via CasADi) |
| OpenCV | 4.8+ |
| PyQt5 | 5.15+ |
| NumPy / SciPy | latest |
| CARLA Simulator | 0.9.16 |

---

### Physics & Mathematics

#### 1. Kinematic Bicycle Model

The MPC uses a **kinematic bicycle model** (no-slip assumption, valid at low-to-medium speed):

$$\dot{x} = v \cos(\psi)$$
$$\dot{y} = v \sin(\psi)$$
$$\dot{\psi} = \frac{v}{L} \tan(\delta)$$
$$\dot{v} = a$$

where:
- \((x, y)\) — vehicle position in world frame
- \(\psi\) — vehicle heading (yaw)
- \(v\) — longitudinal speed (m/s)
- \(\delta\) — front-wheel steering angle (rad)
- \(a\) — longitudinal acceleration (m/s²)
- \(L\) — wheelbase (fixed at vehicle model value)

**Discrete-time form** (Euler, step \(\Delta t\)):

$$x_{k+1} = x_k + v_k \cos(\psi_k)\,\Delta t$$
$$y_{k+1} = y_k + v_k \sin(\psi_k)\,\Delta t$$
$$\psi_{k+1} = \psi_k + \frac{v_k}{L}\tan(\delta_k)\,\Delta t$$
$$v_{k+1} = v_k + a_k\,\Delta t$$

---

#### 2. MPC Optimal Control Problem

At each control step the MPC solves:

$$\min_{\mathbf{u}} \sum_{k=0}^{N-1} \left[ w_\text{cte}\,e_\text{cte}^2 + w_\psi\,e_\psi^2 + w_v\,(v_k - v_\text{ref})^2 + w_\delta\,\delta_k^2 + w_a\,a_k^2 + w_{\dot\delta}\,(\delta_{k+1}-\delta_k)^2 + w_{\dot a}\,(a_{k+1}-a_k)^2 \right]$$

subject to:

$$|\delta_k| \leq \delta_{\max} = 0.7\ \text{rad}$$
$$|\delta_{k+1} - \delta_k| \leq \dot\delta_{\max}$$
$$a_{\min} \leq a_k \leq a_{\max}$$
$$\text{Bicycle dynamics } \forall k \in [0, N-1]$$

**State vector**: \(\mathbf{x}_k = [x,\, y,\, \psi,\, v]^\top\)

**Control vector**: \(\mathbf{u}_k = [\delta,\, a]^\top\)

**Errors**:
- Cross-track error: \(e_\text{cte} = \) lateral distance from ego centre to reference polynomial
- Heading error: \(e_\psi = \psi - \arctan(p'(s))\) where \(p(s)\) is the reference polynomial

---

#### 3. Adaptive MPC Weights

Weights adapt based on speed \(v\) and lane curvature \(\kappa\):

$$w_\text{cte} = 1 + 1.2\,\kappa_\text{norm} + 0.5\,v_\text{norm}$$
$$w_\psi = 1 + 0.8\,\kappa_\text{norm} + 0.3\,v_\text{norm}$$
$$w_{\dot\delta} = 1 + 0.5\,\kappa_\text{norm} - 0.3\,v_\text{norm}$$

where \(\kappa_\text{norm} = \min(1,\,|\kappa|\times 50)\) and \(v_\text{norm} = \min(1,\,v/v_\text{high})\).

**Insight**: higher \(|\kappa|\) → increase CTE weight to track curves accurately; higher speed → increase CTE and heading weight to compensate for inertia lag.

---

#### 4. Adaptive Horizon

$$N = \begin{cases} N_\text{high} = 12 & \text{if } |\kappa| < 0.025 \text{ and } v \geq 0.7\,v_\text{high} \\ N_\text{low} = 8 & \text{otherwise} \end{cases}$$

---

#### 5. Dynamic Lookahead

Reference path is sampled along a dynamic lookahead distance:

$$L_\text{ahead} = \max\bigl(L_\text{min},\; v \cdot T_\text{ahead}\bigr)$$

where \(L_\text{min} = 6\) m and \(T_\text{ahead} = 1.5\) s.

---

#### 6. Pure Pursuit Steering Angle

When MPC confidence is low, Pure Pursuit computes steering as:

$$\delta = \arctan\!\left(\frac{2 L \sin\alpha}{L_d}\right)$$

where:
- \(L_d\) — lookahead distance to target waypoint
- \(\alpha\) — angle between vehicle heading and line to target point
- \(L\) — wheelbase

---

#### 7. BEV Perspective Transform

The forward camera image is warped to a top-down (Bird's Eye View) using a homography \(H\):

$$\mathbf{p}_\text{BEV} = H \cdot \mathbf{p}_\text{cam}$$

Source trapezoid (640×480 camera):

| Point | x | y |
|-------|---|---|
| Top-left | 140 | 220 |
| Top-right | 500 | 220 |
| Bottom-right | 625 | 475 |
| Bottom-left | 15 | 475 |

Destination rectangle (640×640 BEV canvas) covers approximately **50 m ahead** and **±8 m lateral**, giving a scale of roughly **0.078 m/pixel**.

---

#### 8. Lane Polynomial Reference

Left and right lane boundaries are fitted as **2nd-order polynomials** in BEV space:

$$x_\text{lane}(y) = a_2 y^2 + a_1 y + a_0$$

The **centre-line** reference for MPC is:

$$x_\text{ref}(y) = \frac{x_\text{left}(y) + x_\text{right}(y)}{2}$$

Curvature is estimated from the leading coefficient:

$$\kappa \approx 2\,a_2$$

---

### AI Architecture — DSUNet

#### Standard U-Net vs DSUNet

| Property | Standard U-Net | DSUNet |
|----------|---------------|--------|
| Conv type | Standard 3×3 | Depthwise Separable |
| Model size | 31.0 M params | ~6.0 M params (**5.16×** lighter) |
| Inference speed | baseline | **1.61×** faster |
| IoU (CARLA test) | — | **0.861** |
| Dice score | — | **0.916** |

#### Architecture Diagram

```
Input RGB (3 × H × W)
        │
   ┌────▼────┐
   │ Encoder │  (DSBlock × 4)
   │  Down   │  channels: 3→64→128→256→512
   └────┬────┘
        │ skip connections
   ┌────▼────┐
   │ Bottleneck│  (DSBlock, 512→1024)
   └────┬────┘
        │
   ┌────▼────┐
   │ Decoder │  (Up + Cat + DSBlock × 4)
   │   Up    │  channels: 1024→512→256→128→64
   └────┬────┘
        │
   ┌────▼──────────┐
   │ Output Conv   │  1×1 Conv → sigmoid
   │ (1 channel)   │
   └───────────────┘
   Lane probability mask (H × W)
```

#### Depthwise Separable Convolution

Standard 3×3 conv: \(C_\text{in} \times C_\text{out} \times 3 \times 3\) multiplications

Depthwise separable = Depthwise + Pointwise:

$$\text{Cost}_\text{DSConv} = C_\text{in} \cdot 3^2 + C_\text{in} \cdot C_\text{out} \cdot 1$$

$$\text{Reduction ratio} = \frac{1}{C_\text{out}} + \frac{1}{9} \approx 8–9\times \text{ per layer}$$

Each DSBlock contains:
```
DepthwiseSeparableConv → BN → ReLU → DSConv → BN → ReLU
```

#### DSUNet Evaluation Results

From `dsunet_training/eval_results/latest/test_results.json`:

| Metric | Mean | Std |
|--------|------|-----|
| IoU | **0.861** | 0.142 |
| Dice / F1 | **0.916** | 0.127 |
| Precision | **0.940** | 0.114 |
| Recall | **0.904** | 0.111 |

---

### Detection Results

**Front-view RGB input → BEV lane detection (spawn point 16)**

| RGB Input | BEV Lane Detection |
|-----------|-------------------|
| ![RGB](docs/assets/detection_rgb.png) | ![BEV](docs/assets/detection_bev.png) |

**Ego-lane mask overlay**

![Ego Mask Overlay](docs/assets/ego_mask_overlay.png)

---

### System Architecture & Workflow

```mermaid
graph TB
    subgraph CARLA ["CARLA Simulator"]
        CAM[Front RGB Camera\n640×480 @ 20 FPS]
        EGO[Ego Vehicle\nTesla Model 3]
        WORLD[World / Traffic]
    end

    subgraph Perception ["Perception Pipeline"]
        UNET[DSUNet\nLane Segmentation]
        MASK[Probability Map\nH×W float32]
        BEV[BEV Warp\nHomography H]
        HIST[Histogram Peak\nLane Start Detection]
        SLIDE[Sliding Window\nBidirectional]
        POLY[2nd-order\nPolynomial Fit]
        CENTRE[Centre-line\nReference]
    end

    subgraph Control ["Control Pipeline"]
        CONF[Confidence\nEstimator]
        MPC[Kinematic Bicycle MPC\nCasADi / IPOPT]
        PP[Pure Pursuit\nFallback]
        SAFETY[Safety Override\nStuck Recovery]
        CMD[steer / throttle / brake]
    end

    subgraph ADAS ["ADAS v2"]
        MODE[Mode Selector\nLKA / LCA / Emergency]
        LC[Lane Change\nPlanner]
        METRICS[Metrics\nRecorder]
        DASH[Qt Dashboard\nReal-time GUI]
    end

    CAM -->|RGB frame| UNET
    UNET --> MASK
    MASK --> BEV
    BEV --> HIST
    HIST --> SLIDE
    SLIDE --> POLY
    POLY --> CENTRE
    CENTRE --> CONF
    CONF -->|high confidence| MPC
    CONF -->|low confidence| PP
    MPC --> SAFETY
    PP --> SAFETY
    SAFETY --> CMD
    CMD --> EGO
    EGO --> WORLD
    WORLD --> CAM
    CENTRE --> MODE
    MODE --> LC
    MPC --> METRICS
    CMD --> DASH
    POLY --> DASH
```

#### Step-by-step Workflow

1. **Frame capture** — CARLA provides 640×480 RGB at 20 FPS via synchronous mode
2. **DSUNet inference** — frame is resized to 256×256, passed through DSUNet; output is upsampled back to 640×480 probability map
3. **Thresholding** — probability map thresholded at 0.08 to handle faint dashed markings
4. **Morphological ops** — dilate (vertical 80 px, horizontal 8 px) → close (large kernel) to connect dashed lines
5. **BEV warp** — perspective homography H warps 640×480 → 640×640 top-down view
6. **Histogram** — column-wise sum in lower half detects left/right lane peak positions
7. **Sliding windows** — N=25 windows track lane pixels bidirectionally; recentre if ≥2 pixels found
8. **Polynomial fit** — RANSAC-like 2nd-order poly fit on each lane; outliers removed by width constraint
9. **EMA smoothing** — α=0.6 exponential moving average on lateral values to reduce jitter
10. **Centre-line** — average of left/right poly evaluated at each look-ahead s position
11. **Confidence** — estimated from pixel count, poly residuals, and lane width consistency
12. **MPC solve** — CasADi/IPOPT solves the OCP over N steps; returns optimal δ, a
13. **Pure Pursuit fallback** — if MPC fails or confidence < threshold, Pure Pursuit takes over
14. **Safety layer** — override brakes if obstacle too close; stuck detector issues reverse manoeuvre
15. **ADAS mode** — Mode Selector chooses LKA, lane-change, or emergency based on context

---

### Project Structure

```
carla_mpc_classical/
├── main.py                    # Main entry point (Qt dashboard)
├── pipeline.py                # Core pipeline orchestrator
├── run_unet_mpc.py            # Headless MPC + U-Net runner
├── config.py / config.yaml    # All tunable parameters
├── carla_input_output.py                # CARLA client / sensor setup
├── state.py                   # Shared vehicle state dataclass
│
├── perception/                # Perception modules
│   ├── lane_detector.py       # U-Net lane detector + post-processing
│   ├── birds_eye_view_lane_pipeline.py   # BEV warp + sliding-window + poly fit
│   ├── ego_lane_tracker.py    # Ego-lane Kalman tracker
│   ├── kalman_lane_tracker.py # General Kalman filter for lanes
│   ├── lane_trajectory.py     # Reference trajectory builder
│   ├── road_perception.py     # Road surface perception
│   ├── gpu_bev_transform.py   # CUDA-accelerated BEV
│   └── unet/                  # U-Net model weights loader
│
├── control/
│   ├── lane_mpc.py            # Kinematic Bicycle MPC (CasADi)
│   └── pure_pursuit.py        # Pure Pursuit fallback controller
│
├── algorithms/
│   ├── reference.py           # Dynamic lookahead + path resampling
│   ├── optimized_reference.py # Optimised reference builder
│   ├── step.py                # Single MPC step orchestration
│   └── fusion.py              # Sensor / reference fusion
│
├── managers/
│   ├── carla_manager.py       # CARLA world + actor management
│   ├── perception_manager.py  # Perception pipeline orchestrator
│   ├── control_manager.py     # Controller selection + execution
│   └── display_manager.py     # Pygame / OpenCV display
│
├── adas_v2/                   # ADAS v2 full system
│   ├── run_adas_v2.py         # ADAS v2 entry point
│   ├── controller.py          # High-level controller wrapper
│   ├── mode_selector.py       # LKA / LCA / Emergency mode
│   ├── lane_change.py         # Lane change planner
│   ├── multi_lane.py          # Multi-lane tracker
│   ├── fusion.py              # ADAS sensor fusion
│   ├── metrics.py             # Performance metrics
│   ├── recorder.py            # Episode recorder
│   └── dashboard.py           # ADAS dashboard
│
├── gui/                       # PyQt5 real-time dashboard
│   ├── main_window.py
│   ├── panels/                # Control, diagnostics, logging, viz panels
│   └── theme.py
│
├── safety/
│   ├── safety_override.py     # Emergency brake / collision avoidance
│   └── stuck_recovery.py      # Stuck detection + reverse manoeuvre
│
├── temporal/
│   └── lane_lstm.py           # LSTM temporal lane smoother
│
├── dsunet_training/           # DSUNet training pipeline
│   ├── train.py
│   ├── evaluate.py
│   ├── model/dsunet.py        # DSUNet architecture
│   ├── dataset/               # CARLA lane dataset loader
│   └── utils/                 # Loss functions, metrics
│
├── bridge/                    # CARLA ↔ Controller bridge
├── core/                      # MPC runner, CARLA interface
├── utils/                     # CUDA utils, device utils, type hints
├── scripts/                   # Helper scripts
│   ├── train/
│   └── debug/
├── tests/                     # pytest test suite
├── docs/assets/               # README assets (GIFs, images)
├── model/                     # Trained model weights (.pth)
├── data/                      # Training dataset
└── logs/                      # Dashboard screenshots, run logs
```

---

### Installation

#### Prerequisites

- Ubuntu 20.04 / 22.04
- Python 3.10+
- CARLA 0.9.16
- CUDA-capable GPU (recommended for DSUNet inference)

#### 1. Clone and set up environment

```bash
git clone https://github.com/Telotubbies/FrontViewPredictiveControl.git
cd FrontViewPredictiveControl

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### 2. Add CARLA Python API to path

```bash
export PYTHONPATH=$PYTHONPATH:/path/to/CARLA_0.9.16/PythonAPI/carla/dist/carla-0.9.16-py3.10-linux-x86_64.egg
```

#### 3. Download / verify model weights

The trained DSUNet weights live at `model/lane_unet_final.pth`.
To retrain from scratch, see [dsunet_training/README.md](dsunet_training/README.md).

---

### Usage

#### Start CARLA

```bash
/path/to/CarlaUE4.sh -RenderOffScreen -carla-rpc-port=2000
```

#### Run with Qt Dashboard (recommended)

```bash
python main.py
```

#### Run ADAS v2

```bash
python adas_v2/run_adas_v2.py
```

#### Run headless MPC + U-Net

```bash
python run_unet_mpc.py
```

#### Train DSUNet

```bash
cd dsunet_training
bash run_training.sh
```

#### Evaluate DSUNet

```bash
cd dsunet_training
bash run_evaluation.sh
```

---

### Configuration

All parameters live in `config.yaml` (loaded automatically by `config.py`):

```yaml
camera:
  CAM_W: 640
  CAM_H: 480
  CAM_FOV: 90

unet:
  UNET_INPUT_W: 256
  UNET_INPUT_H: 256
  UNET_INPUT_W_INFER: 640
  UNET_INPUT_H_INFER: 480

mpc:
  MPC_DT: 0.1           # Control timestep (s)
  MPC_MAX_STEER: 0.7    # Max steering angle (rad)
  MPC_V_REF: 8.0        # Target speed (m/s ≈ 29 km/h)
  MPC_W_CTE: 2.0        # Cross-track error weight
  MPC_W_EPSI: 1.0       # Heading error weight
  MPC_W_V: 0.5          # Speed error weight

bev:
  BEV_W: 640
  BEV_H: 640
```

---

### Testing

```bash
# Run all tests
pytest tests/ -v

# Unit tests only
pytest tests/test_lane_mpc.py tests/test_reference.py -v

# Integration
pytest tests/test_integration.py -v -m integration
```

---

### Deployment / Evaluation

```bash
python scripts/evaluate_run.py
```

---

### Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit: `git commit -m 'feat: describe change'`
4. Push: `git push origin feature/your-feature`
5. Open a Pull Request against `main`

---

### License

This project is licensed under the [MIT License](LICENSE).

---

### Acknowledgements

- [CARLA Simulator](https://carla.org/) — Unreal Engine autonomous driving simulator
- [CasADi](https://web.casadi.org/) — Symbolic framework for numerical optimisation
- [IPOPT](https://github.com/coin-or/Ipopt) — Interior-point nonlinear optimiser
- DSUNet based on: *"End-to-End Deep Learning of Lane Detection and Path Prediction for Real-Time Autonomous Driving"* (arXiv:2102.04738)
- Adaptive weight strategy inspired by: *"Weight Adaptive Path Tracking Control for Autonomous Vehicles"*
