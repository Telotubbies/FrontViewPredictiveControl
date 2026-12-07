# FSD-like Autonomy (Math + YOLO26, no RL) — Project Roadmap

**Goal:** a CARLA 1.0 car that drives city routes end-to-end like Tesla FSD from the driver's seat: it follows a route, keeps and changes lanes, obeys lights and stop lines, handles intersections, yields to pedestrians and cyclists, and shows its "mind" on the command center. Only cameras are used at runtime.

**Rule set (user decision 2026-12-04):**
- AI = **any pretrained model** (user, 2026-12-04: "ai ใช้อันไหนก็ได้เน้น performance and low latency", i.e. any model is fine, focus on performance and low latency). It replaces the earlier YOLO26-only rule. Each perception slot picks the model that wins a latency + accuracy bench on PC B (P1). Candidates:
  - detect: YOLO26n (measured 5.5 ms live), RT-DETR
  - road segmentation: PIDNet-S / DDRNet-23-slim, pretrained on Cityscapes
  - lanes: UFLDv2, pretrained on CULane, against the math `lane_cam.py`
  - depth: YOLO26n-depth, Depth Anything V2-Small metric
- **No reinforcement learning**, anywhere.
- Everything after perception is **math**: geometry, Bayesian filtering, optimisation, and control.
- **No model training of any kind (user decision 2026-12-04).** YOLO26 runs with the pretrained weights Ultralytics ships. There is no fine-tuning, no imitation learning, no teacher–student or end-to-end network, and no learned head. Anything YOLO26 does not detect out of the box is solved with math (§4 P1).
- No end-to-end planner of any kind. This is a deliberate choice, explained in §2.

**Scope:** this is a roadmap. Each phase below gets its own TDD plan (writing-plans format) before any code. The existing stack rules still bind:
- `adas/` holds pure per-tick functions with frozen dataclasses.
- New features are opt-in flags. With the flags off, the 51-run identity check must still pass.
- Do not modify `src/`.
- Runs go on PC B (RTX 3080 Ti, CARLA `-quality-level=Low`).
- Outputs go to `B:\06_Media\ADAS_CommandCenter`.

---

## 1. What Tesla actually does, and what we copy

| Tesla FSD | Public evidence | Our equivalent |
|---|---|---|
| Vision-only: 8 cameras, no LiDAR/radar at runtime | AI Day 2021/2022; industry reports | CARLA camera rig only; LiDAR/truth used **only** for offline evaluation (shadow mode, already built) |
| HydraNet multi-task backbone → BEV features | AI Day 2021 | YOLO26 det + seg + depth per camera → geometric lift to BEV (IPM + depth) |
| Occupancy network (3D voxels, flow) | CVPR 2023 WAD talk | Log-odds occupancy grid built from YOLO26-depth + seg ("drivable / not") with ego-motion compensation |
| Vector lanes ("lane language") | AI Day 2022 | Math lane detector (exists: IPM + paint ridge filter + robust cubic fit) extended to all lanes → lane graph matched to CARLA route |
| Planner up to v11: interaction search + trajectory optimisation | AI Day 2021 (MCTS-like tree + cost optimisation) | Frenet lattice candidates (Werling) + cost ranking + piecewise-jerk QP (Apollo) + IDM interaction rollouts |
| v12+: one end-to-end network trained on fleet video (imitation) | Tesla statements; surveys | **Not copied.** No fleet data, AI restricted to YOLO26, and no RL. Rule-based/optimisation planners are competitive in closed loop (PDM-Closed, §2) |
| Visualisation of what the car sees and plans | FSD UI | Existing RViz command center + Dreamview-like 3D view |

"FSD-like" therefore means **like FSD in behaviour and UX**. The architecture is modular (the Apollo/Autoware style), not end-to-end. Tesla has published no full architecture paper, so the rows above rest on talks and secondary analyses.

## 2. Why math planning instead of learned planning

- **PDM-Closed** (Dauner et al., CoRL 2023) uses an IDM-based rule planner with a few centreline offsets and scoring. It won the nuPlan 2023 closed-loop challenge over learned planners. Closed-loop driving rewards robust rules; open-loop imitation metrics (L2) do not predict closed-loop quality.
- **Apollo EM planner** (Fan et al. 2018) and **piecewise-jerk QP** (Zhang et al. 2021) have run on real roads at scale with DP + QP and no learning.
- **openpilot** shows the opposite camp: a supervised policy trained in a world-model simulator, still not RL. It needs a fleet-scale dataset we do not have.
- **UniAD / VAD / SparseDrive / DiffusionDrive** are strong open-loop results. They need nuScenes-scale labels, multi-GPU training, and a network outside the YOLO26 rule.

**Decision:** the only learned component is pretrained YOLO26, used as shipped. Lanes, drivable space, prediction, planning, control and safety are explicit math that we can test, bound, and explain on the HMI. The user rejected an end-to-end teacher–student option (2026-12-04): no training.

## 3. Target architecture (per tick, 20 Hz)

```
 cameras (front x3, sides x2, rear x1)          [CARLA rig, adas/carla_bridge/sensors.py]
   │
   ├─ YOLO26 detect (pretrained) → boxes, class  [adas/perception/ai_detector.py  (exists)]
   ├─ YOLO26 seg    (pretrained) → object masks  [adas/perception/seg_yolo.py      (new P1)]
   ├─ YOLO26 depth  (pretrained) → depth map     [adas/perception/depth_yolo.py    (new P1)]
   ├─ MATH lanes: IPM + ridge filter + fit       [adas/perception/lane_cam.py      (exists, extend P2)]
   └─ MATH lights: HSV lamp classifier           [adas/perception/light_cam.py     (exists)]
   │
 GEOMETRY  box+mask+depth → 3D object; depth → point cloud  [adas/perception/lift.py (new P2)]
 GROUND   RANSAC ground plane on the depth cloud → drivable [adas/perception/ground.py (new P2)]
 OCCUPANCY log-odds grid 0.2 m, ego-motion warped           [adas/perception/occupancy.py (new P2)]
 LOCALIZE Frenet EKF + lane-map match                       [adas/localization (exists)]
   │
 TRACK    IMM (CV + CTRV) Kalman, Hungarian association     [adas/perception/tracker.py (upgrade P3)]
 PREDICT  lane-following + CTRV, k=3 modes, 4 s             [adas/prediction/ (new P3)]
   │
 ROUTE    A* on CARLA topology → lane sequence              [adas/planning/route.py (new P4)]
 BEHAVIOR statechart: follow / change / stop-line / yield / turn  [adas/planning/behavior.py (exists, extend)]
 MOTION   Frenet lattice → collision check vs occupancy+predictions
          → cost rank → piecewise-jerk QP (path, speed)     [adas/planning/lattice.py, pjso.py (new P4)]
   │
 CONTROL  lateral MPC + longitudinal (exists)               [adas/control]
 SAFETY   RSS shield, AEB, envelope, MRM (exists)            [adas/safety, adas/features/aeb.py]
 HMI      command center, 3D twin, FSD-style viz (exists)   [adas/ros, adas/hmi]
```

## 4. Phases

Each phase has an exit gate measured in CARLA on PC B. A phase is not done until its gate is met **and** the standing gates pass: full pytest, pyflakes, CRLF check, and the flags-off identity check.

### P0: Close out the current master plan (prerequisite)
- V2, Task A (M9 +0.5 m station fault), M5 docs, M6 wiring (`j_kappa_cap`, `vru_caution`, twin with yolo26), M7/V4 live validation, including hearing the HMI sound.
- **Exit:** master plan rows all green; ledger closed.

### P1: Camera rig + YOLO26 perception suite
- Rig: 6 cameras (front wide, front main, front narrow, two B-pillars, rear). Start with the 3 front cameras if the GPU budget fails.
- **Bench first (P1.0).** Build `adas/perception/bench.py`. It replays 500 recorded CARLA frames through each candidate model and measures:
  - p50 and p99 latency on the 3080 Ti, with CARLA Low running and in FP16/TensorRT form
  - accuracy against CARLA truth (detection recall, road IoU against the CARLA semantic camera, lane lateral error, depth AbsRel)

  Per slot, pick the most accurate model that fits its latency share. A pretrained model replaces a math module only if it beats it on both accuracy and latency. Otherwise the math module stays.
- Latency shares (sum ≤ 35 ms per tick): detect ≤ 8 ms, road seg ≤ 10 ms, lanes ≤ 5 ms, depth ≤ 12 ms. Models can run on alternate ticks (10 Hz) to fit.
- YOLO26n detect on all cameras, batched in one forward pass. YOLO26n-seg (pretrained COCO instance masks, for object footprints) and YOLO26n-depth on the front main camera. All weights are used as shipped; nothing is trained.
- Pretrained COCO classes have no lane, road or crosswalk. Those come from math in P2. Classes COCO lacks are not detected; this is a known limit.
- Pretrained depth is relative or mis-scaled in CARLA. Fix the scale per frame by math: least-squares fit of depth to the flat-ground IPM range on road pixels just ahead of the bumper.
- Budget: perception ≤ 35 ms per tick total on the 3080 Ti alongside CARLA Low. TensorRT FP16 export is allowed; it is a conversion, not training.
- **Exit:**
  - detection recall ≥ 0.8 within 40 m (shadow mode vs truth)
  - depth AbsRel ≤ 0.15 within 50 m after scale fitting

### P2: Vision BEV: lift, occupancy, vector lanes
- Lift: unproject box-bottom and mask pixels with depth and camera extrinsics, then fuse across cameras. An object's 3D position is depth-median inside the mask; yaw comes from track velocity.
- Occupancy: 2D log-odds grid (`l += log(p/(1-p))`), clamped, with a decay. Ego-motion is compensated from odometry. Each cell is free, occupied, or unknown. This is our math "occupancy network".
- Drivable space: RANSAC plane fit on the depth point cloud. Points on the plane and outside every YOLO mask are free; points above it are obstacles, including objects YOLO cannot name. This replaces a learned road segmenter.
- Lanes: extend `lane_cam.py` from the ego lane to every visible boundary by searching for ridge peaks at multiples of the lane width. Track each boundary with a Kalman filter on the cubic coefficients, then associate it to the CARLA map lane for route context. Crosswalks and stop lines are wide paint bands across the lane, found with the same ridge filter turned 90°.
- **Exit:**
  - object BEV position RMSE ≤ 0.5 m at 20 m and ≤ 1.5 m at 50 m
  - lane lateral error ≤ 0.15 m at 30 m (ego and adjacent lanes)
  - stop-line distance error ≤ 1.0 m at 20 m
  - occupancy false-free rate < 1 % in the ego corridor

### P3: Tracking + prediction
- Upgrade the tracker to IMM (CV + CTRV), with Mahalanobis gating, Hungarian assignment, and track management (tentative → confirmed → coasting).
- Prediction: lane-following hypotheses (centreline + IDM speed) plus a CTRV free-motion hypothesis. Mode probabilities come from the lateral offset and heading to each lane. Pedestrians use CV plus crosswalk intent.
- **Exit:**
  - prediction ADE ≤ 1.0 m and FDE ≤ 2.5 m at 3 s (vehicles)
  - ID switches < 1 per 100 m of route

### P4: Planning (the core of "FSD-like")
- Route: A* over the CARLA topology graph gives a lane sequence and the required lane changes.
- Behavior: extend the existing statechart with: lane-follow, prepare-lane-change (gap check), lane-change, approach stop line (red, amber, stop sign), unprotected-turn (gap acceptance with time-to-arrival), yield to VRU, creep, and MRM.
- Motion:
  - Generate a Frenet lattice: lateral end offsets × end times, quintic in `d(s)` and quartic in `s(t)`.
  - Check each candidate for collisions against the occupancy grid and the predicted trajectories.
  - Rank by cost: jerk, lateral offset, speed tracking, a TTC-based risk term, and the route.
  - Refine the winner with a piecewise-jerk QP for the path, then a speed QP (OSQP: already installed in the fvpc_adas venv).
  - Use the IDM rollout of the leader inside the cost, in the PDM-Closed style.
- **Exit:**
  - CARLA route suite (Town01–05/10, ≥ 30 routes): route completion ≥ 90 %
  - zero collisions caused by ego
  - red-light runs = 0
  - comfort: |jerk| ≤ 2.5 m/s³ for 95 % of the route

### P5: Control
- Keep the existing lateral MPC and longitudinal controller. Track the QP trajectory, and add a speed-dependent horizon if needed.
- **Exit:** tracking error ≤ 0.2 m lateral and ≤ 0.5 m/s speed on the P4 suite.

### P6: Safety and degraded modes
- Keep the RSS shield, AEB and envelope as an independent check over the planner. They use the occupancy grid and tracks, not the planner's intent.
- Add perception-health monitors:
  - camera blocked or dark
  - YOLO latency over budget
  - lane confidence low
  - depth inconsistent with track
  - Each one feeds the statechart: degrade, then hand over, then MRM.
- **Exit:**
  - fault-injection suite (camera drop, 2× latency, wrong light colour) always ends in a safe stop
  - no shield bypass

### P7: Evaluation (CARLA Leaderboard-style)
- Metrics: Driving Score = route completion × infraction penalty; collisions per km; red-light and stop violations; time-outs; comfort.
- Three configurations isolate where errors come from:
  - A, oracle: truth perception + our planner
  - B: YOLO26 perception + our planner
  - C: B + fault injection
- Run nightly on PC B. Outputs go to `B:\06_Media\ADAS_CommandCenter\eval_<date>` with videos.
- **Exit:** B ≥ 0.8 × A in Driving Score.

### P8: FSD-style visualisation
- In the existing command center, add the occupancy grid, vector lanes, predicted paths (fanned by mode probability), the planned trajectory with its speed colour ramp, and the behaviour state banner ("Yielding to pedestrian", "Waiting for gap").
- **Exit:** a user walkthrough on a live run; screenshots saved.

## 5. Order and dependencies

P0 → P1 → P2 → (P3 ∥ P4-route/behavior) → P4-motion → P5 → P6 → P7, with P8 growing alongside from P2 on.

P4 can start early on **oracle perception** (config A), so planning progress is not blocked by perception quality. This is the main schedule lever.

## 6. Risks

| Risk | Mitigation |
|---|---|
| GPU: CARLA + 3–4 YOLO26 models on one 12 GB card | n-size models, TensorRT FP16, depth/seg only on front main, other cameras detect-only at 10 Hz |
| Monocular depth scale drift | Check against flat-ground IPM for road pixels; fuse with box-height prior per class |
| CARLA ↔ real gap | Out of scope; this project targets CARLA. Real-car work needs a separate safety case |
| Planner corner cases (unprotected left, jams) | Scenario library from CARLA Leaderboard scenarios; oracle config first |
| Pretrained COCO classes miss CARLA-specific things (no lane/road/sign classes) | Math detectors for lanes, stop lines and lights; ground-plane obstacles catch unnamed objects |
| Scope creep toward training or end-to-end learning | Rejected by the user (2026-12-04); any change needs a new user decision |

## 7. References

Papers:
- Fan et al., *Baidu Apollo EM Motion Planner*, 2018 — https://arxiv.org/abs/1807.08048
- Zhang et al., *Optimal Vehicle Path Planning Using Quadratic Optimization for Baidu Apollo Open Platform*, 2020/21 — https://arxiv.org/abs/2112.02132
- Zhou et al., *DL-IAPS and PJSO: path/speed decoupled trajectory optimization*, 2020 — https://arxiv.org/abs/2009.11135
- Werling et al., *Optimal Trajectory Generation for Dynamic Street Scenarios in a Frenét Frame*, ICRA 2010 — doi:10.1109/ROBOT.2010.5509799
- Treiber, Hennecke, Helbing, *Congested traffic states… (IDM)*, 2000 — https://arxiv.org/abs/cond-mat/0002177
- Shalev-Shwartz et al., *On a Formal Model of Safe and Scalable Self-driving Cars (RSS)*, 2017 — https://arxiv.org/abs/1708.06374
- Dauner et al., *Parting with Misconceptions about Learning-based Vehicle Motion Planning (PDM-Closed)*, CoRL 2023 — https://arxiv.org/abs/2306.07962
- Goff et al. (comma.ai), *Learning to Drive from a World Model*, CVPRW 2025 — https://arxiv.org/abs/2504.19077
- Hu et al., *UniAD: Planning-oriented Autonomous Driving*, CVPR 2023 — https://arxiv.org/abs/2212.10156
- Jiang et al., *VAD: Vectorized Scene Representation*, ICCV 2023 — https://arxiv.org/abs/2303.12077
- Sun et al., *SparseDrive*, 2024 — https://arxiv.org/abs/2405.19620
- Survey: *End-To-End Planning of Autonomous Driving in Industry and Academia 2022–2023* — https://arxiv.org/abs/2401.08658

Open projects / docs:
- Baidu Apollo — https://github.com/ApolloAuto/apollo
- Autoware Universe — https://github.com/autowarefoundation/autoware_universe
- openpilot — https://github.com/commaai/openpilot
- Ultralytics YOLO26 — https://docs.ultralytics.com/models/yolo26/ ; depth task — https://docs.ultralytics.com/tasks/depth
- Open-source AD platform comparison (Autoware vs Apollo), 2025 — https://arxiv.org/html/2501.18942v1
- Tesla FSD secondary analysis (unofficial) — https://kvynlim.github.io/industry-research/80-industry-intel/companies/tesla/fsd-production
