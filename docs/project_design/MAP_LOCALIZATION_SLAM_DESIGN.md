# Map, Localization and SLAM Design (proposal, not implemented)

Status: **PROPOSED**. Design-review draft from 2026-11-26. No code exists for this yet. The thresholds marked *PROPOSED* are design choices and have not been measured. Every result quoted from the existing system is `[SIM-SURROGATE]`.

## 1. Why this is needed

The surrogate still runs in **ground-truth map mode**:

- The MPC (`adas/control/lateral_mpc.py`) and the speed planner read map curvature κ(s) at the vehicle's *true* station s.
- The lane camera gives e_y, e_psi and κ with noise and dropouts.
- No part of the system estimates where the vehicle is on the map.

This is the largest remaining shortcut between the surrogate and a deployable chain. Curvature preview is what lets the MPC steer into a curve before the lane camera can see it. Without a pose on the map, that preview is not available.

## 2. Scope

| ID | Component | Surrogate (now) | CARLA (later, needs the server) |
|---|---|---|---|
| A | Lane-level map interface | `adas.road.Path` + landmark list | `carla.Map` / OpenDRIVE converted to the same interface |
| B | Map-relative localization EKF | wheel speed + yaw-rate odometry, lane camera, landmark range-bearing | same filter; GNSS optional |
| C | Landmark SLAM (unknown landmark positions) | EKF-SLAM in numpy (small N) | factor graph (GTSAM, see §6) |
| D | LiDAR odometry + loop closure | — | KISS-ICP + pose-graph |
| E | Monitor M9: localization integrity | NIS test, covariance bound, map/camera κ consistency | same |
| F | Evaluation and visualisation | ATE/RPE (`evo`), Rerun | same |

## 3. Frames and models

The frame is CARLA left-handed: x forward, y right, ψ clockwise. In Frenet terms, l = e_y > 0 means right of the lane centre, and κ > 0 means a right turn.

### 3.1 Localization EKF (world frame)

The state is **x = [x, y, ψ, v, b_r]**, where b_r is the yaw-rate gyro bias. Inputs are the measured speed v_m and the measured yaw rate r_m.

Process model (Euler step, Jacobian F evaluated at the estimate):

    x' = x + v cos ψ · dt
    y' = y + v sin ψ · dt
    ψ' = ψ + (r_m − b_r) · dt
    v' = v_m            (v is measured directly; its process noise covers wheel slip)
    b_r' = b_r          (random walk)

Measurements:

- **Lane camera.** z = [e_y, e_psi]. The model is h(x) = project(x, y, ψ) onto the map path, which gives (s, e_y, e_psi). The Jacobian uses the local normal n = (−sin ψ_ref, cos ψ_ref):
  - ∂e_y/∂(x, y) = n
  - ∂e_psi/∂ψ = 1
- **Landmark j** at a known map position (X_j, Y_j). The measurement is range and bearing:
  - ρ = ‖p_j − p‖
  - β = atan2(Y_j − y, X_j − x) − ψ
- **Station observability.** The camera does not constrain s along the road. Landmarks, curvature signature matching and GNSS do. This is the main observability risk (see §7, R1).

### 3.2 Landmark EKF-SLAM

Landmark positions are appended to the state: x_aug = [x, y, ψ, v, b_r, X_1, Y_1, …].

- **Initialisation.** A new landmark is placed by inverting the range-bearing measurement, with a large covariance.
- **Data association.** Nearest neighbour with a Mahalanobis gate, d² = νᵀ S⁻¹ ν < χ²₂(0.99) = 9.21. A track is confirmed after M of N detections (*PROPOSED* 3 of 5).
- **Size.** On a 1 km road there are fewer than 50 landmarks. The cost is O(n²) per update, which is fine for dense EKF-SLAM.

### 3.3 Localization integrity (monitor M9)

- **Windowed NIS.** The statistic is ε_k = Σ over the last N updates of νᵀ S⁻¹ ν, which is χ² distributed with N·m degrees of freedom.
  - Integrity is *degraded* when ε_k > χ²_{N·m}(0.999).
  - Integrity is *lost* when it stays degraded longer than T_loc_max.
- **Covariance bound.** The bound is 3·σ_l < *PROPOSED* 0.3 m. σ_l is the lateral standard deviation, obtained by projecting the covariance P onto n.
- **Curvature consistency.** The check is |κ_map(ŝ) − κ_cam| < *PROPOSED* 0.01 1/m, sustained over 0.5 s. It catches errors in station s, which the camera alone cannot see.

## 4. Data flow and consumers

```
sensors -> odometry (v, r) ---------+
        -> lane camera (e_y, e_psi, kappa) ---> Localization EKF / SLAM --> pose + covariance
        -> landmark detector (rho, beta) ---+                                 |
map (Path, landmarks, speed limits) -----------------------------------------+
pose on map --> MPC curvature preview kappa(s_hat + k v dt)
            --> speed planner curve envelope, TSR map prior
            --> M9 integrity monitor --> supervisor guards
```

Today the MPC and the planner index the map at the true station. After this change they index it at the estimated station ŝ.

## 5. Statechart changes

The guards are added to the existing table; no new states are introduced.

| Guard | Meaning | Added to |
|---|---|---|
| `loc_degraded` | M9 degraded | T5 (ENGAGED → DEGRADED) as a new clause |
| `loc_lost_gt_max` | M9 degraded for longer than T_loc_max (*PROPOSED* 2 s) | T6 (ENGAGED → MRM), T9 (DEGRADED → MRM) |
| `loc_ok_held` | M9 OK held for T_hyst | conjoined into `recovered_held` (T8) and `h_ok` (T4) |

**Behaviour in DEGRADED with `loc_degraded`:**

- The MPC drops the map preview and uses κ_cam only, which is the lane-only mode.
- The speed planner caps the speed at the camera-visible envelope.
- The existing L1 bound (DEGRADED ≤ t_deg_max = 10 s) still applies.

## 6. Ready-made tools

Install status was checked on 2026-11-26 in this venv (Python 3.12.10, Windows).

| Tool | Use | Status here |
|---|---|---|
| Rerun (`rerun-sdk` 0.44) | Command-centre viewer: map, pose, covariance, landmarks, all signals | installed, in use (`adas/viz`) |
| `evo` 1.38.1 | ATE/RPE trajectory metrics | available on PyPI |
| `kiss-icp` 1.3.0 | LiDAR odometry in CARLA | available on PyPI |
| GTSAM | Factor-graph SLAM (iSAM2) | **no PyPI wheel for Python 3.12 on Windows** (`pip index versions gtsam`: no matching distribution). Options: conda-forge, WSL, or skip it (see below). |
| scipy `least_squares` (sparse Jacobian) | Offline batch pose-graph smoother, as a cross-check for the EKF | already installed |
| CARLA `carla.Map` (`get_waypoint`, `generate_waypoints`, `to_opendrive`) | Lane-level map source | needs the CARLA server, which is on drive B. Not run. |

Recommendation: use **numpy EKF / EKF-SLAM** for the surrogate, and **scipy** for the batch cross-check. Bring in GTSAM only if CARLA LiDAR SLAM needs it, using conda-forge or WSL.

## 7. Risks

- **R1. Station s is weakly observable on long straights without landmarks.**
  - Mitigations: landmark density, GNSS, and curvature-signature matching.
  - Test: a 500 m straight with no landmarks, where σ_s should grow and M9 should flag it.
- **R2. Wrong landmark association** causes a pose jump.
  - Mitigations: the Mahalanobis gate, M-of-N confirmation, and the NIS monitor.
- **R3. A wrong ŝ gives a wrong curvature preview**, so the MPC steers into a curve that is not there.
  - Mitigations: the curvature-consistency check, and the existing κ plausibility bound in M3.
- **R4. Results may not transfer.** Surrogate noise models are assumed, and CARLA sensor noise and timing will differ.
- **R5. GTSAM is not available on this Python** (§6).

## 8. Phases

All acceptance numbers are *PROPOSED*.

| Phase | Deliverable | Acceptance |
|---|---|---|
| M9 | Map interface + landmarks in scenarios; landmark sensor model | Unit tests on frames; Rerun shows the landmarks |
| M10 | Localization EKF; MPC and planner switched to ŝ | Catalogue passes with the EST map; lateral ATE < 0.10 m RMS; station ATE < 0.5 m RMS (with landmarks) |
| M11 | Monitor M9 + statechart guards | Fault injections (landmark dropout, wrong association, κ map error) reach DEGRADED or MRM within bounds; P1–P8 and L1–L4 still hold |
| M12 | EKF-SLAM (unknown landmarks) + scipy batch cross-check | Landmark position error < 0.5 m; EKF consistent (ANEES in the 95 % χ² band) |
| M13 | CARLA: OpenDRIVE map adapter, KISS-ICP odometry | Needs the CARLA server (drive B); owner approval required |

## 9. Design meeting outcomes (2026-11-26)

The meeting was held with opencode (DeepSeek v4.1 flash) in three roles: localization/SLAM, functional safety, and QA. It read the code but ran nothing, so all numbers are PROPOSED. Its claims about the code were checked against the source afterwards.

### Claims checked against the code

- **VERIFIED.** The ground-truth map has four consumers:
  - the MPC preview (`lateral_mpc.py:100`, `kappa_profile(inp.rear.s, …)`);
  - the speed cap (`runner.py:178`, `curve_speed_envelope(path, s, …)`);
  - the generated lane camera (`runner.py:222`, `measure_lane(truth.rear, …)`);
  - the station frame used for objects, signs and collision.

  DEGRADED currently removes none of them.
- **VERIFIED.** `_estimated_input` (`runner.py:127`) patches only e_y, e_psi and κ. Pose, `rear.s` and `path` remain ground truth.
- **VERIFIED.** No covariance exists; the lane tracker is a fixed-gain filter. M9's NIS check therefore depends on the EKF.
- **VERIFIED.** The surrogate's camera and its landmarks are both generated from the same `Path`. A map-vs-camera check is only a fault-injection detector in the surrogate.
- **CORRECTED.** The meeting said dead-reckoning uses the map's κ. In fact `track_lane` propagates with the camera's κ (`sensors.py:88–96`). A map error reaches the lane-only fallback through the speed cap and the MPC preview, not through the tracker.

### Agreed changes to this proposal

1. **Estimator state.** Replace the world-frame EKF in §3.1 with a Frenet EKF, [s, e_y, e_psi] plus at most 2 biases (wheel scale, gyro). Use a timestamped measurement buffer.
2. **Map interface.** The interface is {κ window, station, trust/provenance}. A **map-trust flag** is honoured by all four map consumers.
3. **M9.**
   - M9 returns facts: `nis_ok`, `cov_trace`, `age_since_update`, `map_cam_mismatch`. The decision is made k-of-n, never on a single sample.
   - Add an **update-age** check, so a frozen filter with small P does not look healthy.
   - When localization is lost, MRM holds the last curvature and decelerates. It does not run pure pursuit on a diverged estimate.
4. **Defer the rest.** Unknown-landmark SLAM (C) and KISS-ICP / loop closure (D) are deferred. KISS-ICP is odometry only; loop closure would be a separate system.
5. **Testing.**
   - Estimator tests run offline on recorded `.npz` sensor fixtures. Ground truth is used only in the scorer.
   - A pose-independence test checks that perturbing the true pose leaves the estimator output unchanged.
   - Statistical checks are aggregated over 30 seeds and never assert on one sample.
   - GT-map mode stays as the regression baseline.
6. **No integrity-coverage claim** for the surrogate beyond the injected faults.

### Revised phase order (supersedes §8)

All acceptance numbers are PROPOSED.

| # | Phase | Acceptance |
|---|---|---|
| 0 | Fixtures, GT-map mode behind a flag, interface freeze, Rerun localization signals | Fixture replay bitwise identical across 3 runs; existing suite green |
| 1 | Frenet EKF, offline | Station RMS ≤ 0.20 m (max 0.50); e_y RMS ≤ 0.10 m; heading RMS ≤ 0.5°; mean NIS within [0.8, 1.2]·dof over 30 seeds |
| 2 | EKF online, behind a flag | GT-mode results unchanged; p99 ≤ 2 ms per tick |
| 3 | M9 + map-trust gates | Map faults (station 0.5 m, κ ×1.2, lateral 0.3 m): degraded within 0.3 s, MRM within 1.0 s, 30 of 30 seeds; 0 false MRM in 30 nominal runs |
| 4 | Landmark fusion + gating + fault matrix | Measurable gain over lane-only |
| 5 | CARLA OpenDRIVE + independent camera | First real integrity test; needs CARLA on drive B |
| 6–7 | KISS-ICP / loop closure (offline); unknown-landmark SLAM | Only if justified by measured drift or an unmapped ODD |

### Open questions for the owner

1. What map error must be tolerated in station, lateral offset and curvature?
2. Is the target camera independent of the map?
3. Is localization loss a P6 fault (0.2 s), or a class of its own (0.5–1.0 s)? P6 and a credible NIS window conflict.
4. What false-MRM rate is acceptable at 60 km/h?
5. Is a local station sufficient, or is a global one needed? This decides whether loop closure and SLAM are in scope.

### Related M8 review findings (opencode)

- **VERIFIED.** `metrics.check_properties` and `compute_metrics` have no caller, so the P/L oracle has never run.
- **VERIFIED.** The arbiter in FAULT returns a_fault = −6 m/s², which overrides AEB.
- **Unverified.** The reviewer also reported vacuous checks (P1, P2, L3) and false positives on legal exits (P4 and L2 against T15 and T13). These are queued as the next fixes, ahead of phase 0.

## 10. Implementation status (2026-11-27, superseded by §11)

Phases 0–3 are built: Frenet EKF `adas/localization/frenet_ekf.py`, fixture replay `adas/localization/replay.py`, M9 `adas/safety/loc_monitor.py`. Phases 4–7 are not started. Numbers below are single runs, not 30-seed statistics, so the phase 1 and phase 3 acceptance criteria are **not yet shown**.

| Case | Map | Station NEES (χ²₁, ideal 1.0) | Map trust | s error RMS [m] | max\|e_y\| [m] | Label |
|---|---|---|---|---|---|---|
| nominal_est | Town04_Opt | 1.87 | 1.00 | 0.04 | 0.051 | [SIM-CARLA, not validated] |
| nominal_est | Town10HD_Opt | 1.17 | 0.99 | 0.03 | 0.380 | [SIM-CARLA, not validated] |

Source: `B:/06_Media/ADAS_CommandCenter/carla_runs/campaign_full_Z_20261127-022421/summary.md`.

- NEES 1.87 on Town04 means the EKF is over-confident in station (variance about 1.9× too small). The station process noise k_v needs retuning; PROPOSED, not done.
- The CARLA camera is still built from the same map, so map-vs-camera coverage (open question 2) is unchanged.
- Related fix (2026-11-27): object `y_rel` is path-relative; `in_path()` no longer subtracts curvature a second time. A real sensor would need a vehicle-to-path transform, which is not implemented.

## 11. Implementation status (2026-12-03)

Surrogate numbers are [SIM-SURROGATE] over 30 seeds (`adas/localization/acceptance.py`). CARLA numbers are [SIM-CARLA, not validated]. Outputs: `B:/06_Media/ADAS_CommandCenter/carla_runs/pcb_20261203/`.

| # | Phase | Status | Evidence |
|---|---|---|---|
| 0 | Fixtures, GT-map mode, freeze | Done | Fixture replay deterministic; 51 surrogate runs bit-identical with the camera gate off |
| 1 | Frenet EKF | PASS | Worst-seed station RMS 0.042 m, max 0.146 m; e_y RMS 0.010 m; heading RMS ≤ 0.054°; landmark NIS/dof 0.95; NEES 0.89 and 0.98 |
| 2 | EKF online | Runs in CARLA | Validation matrix, 15 nominal_est runs on 3 towns: trust 1.00, station error RMS 0.02–0.04 m, NEES mean 1.09 (0.52–1.77) |
| 3 | M9 and map trust | **1 of 3 map faults FAILS** | Curvature ×1.2 and lateral +0.3 m: 30/30 and 30/30. **Station +0.5 m: degraded in time 0/30, MRM in time 8/30.** False MRM 0/90 |
| 4 | Landmarks, gating, faults | Done | Station 0.026 m against 0.441 m lane only; 12.9–35.6× gain under 6 of 7 sensor faults; **range bias +0.5 m: no gain (1.0×)** |
| 5 | Independent camera in CARLA | **Built, acceptance NOT met** | Table below |
| 6–7 | KISS-ICP, loop closure, SLAM | Not built | Station error 0.02–0.04 m with landmarks gives no drift that justifies it. Open question 5 (global station) is still the owner's; a global station would reopen this |

Phase 5: a classical lane detector on the CARLA image (`adas/perception/lane_cam.py`, `adas/carla_bridge/lane_eye.py`) replaces the map-derived lane; the EKF stays as reference. 6 routes, 40 s, campaign `cam_d`:

| Route | max\|e_y\| [m] | Peak a_y [m/s²] | Outcome |
|---|---|---|---|
| Town04 s04 | 0.15 | 3.16 | Full run, 3 DEGRADED episodes, 10/11 checks (a_y over 3.0) |
| Town05 s32 | 0.11 | 1.87 | Full run |
| Town03 s46 | 0.23 | 2.88 | MRM at 33.5 s, safe stop |
| Town05 s01 | 0.14 | 0.64 | MRM at 7.1 s, safe stop |
| Town04 s23 | **1.79** | **4.50** | FAIL: the camera follows the wrong branch at a fork; DEGRADED 21.5 s, MRM 22.4 s |
| Town10 s05 | 0.10 | 0 | Never engaged (STANDBY) |

- 2 of 6 routes drive the full run. CTL-10 (max\|e_y\| ≤ 0.70 m) is broken by Town04 s23.
- The gate `CAM_GATE_EY` was chosen after seeing these routes, so they are not hold-out data.
- A heading gate (0.08 rad) was tried on the same routes (`cam_e`): Town04 s23 went to 1.72 m and 4.19 m/s², still a FAIL. It was removed.
- Objects and landmarks are still surrogate (landmarks come from truth), so the EKF fallback looks better than a real system would.
- The camera mode loosens the map-curvature check (`CAM_KAPPA_MISMATCH` 0.007).
- The detector takes up to 24–36 ms per tick on PC B and M5 does not count it.
- Learned lane detection was not used: no trained weights or torch were found for this stack.
