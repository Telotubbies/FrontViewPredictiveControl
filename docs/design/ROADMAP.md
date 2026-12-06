# adas roadmap

Status as of 2026-12-07. Evaluation configs: **SIM** (simulator data) and **REAL** (sensors only:
cameras, LiDAR, radar, IMU, GNSS + offline HD map). CARLA 1.0 only. Fine-tuning allowed; no RL.

Related: `ADAS_SENSOR_ONLY_ARCHITECTURE.md`, `OPEN_SOURCE_COMPONENTS.md`, `TRAINING.md`,
`CPP_RUST_MIGRATION.md`.

## Done-definition for REAL

0 collisions, 0 red-light runs, Driving Score >= 0.9 x SIM-baseline, route completion >= 90 % of
baseline, loop p99 < 45 ms, all on the 36 non-holdout routes; one labelled holdout run, no tuning after.

## Work stream 1 - REAL driving quality (6 steps)

| # | Step | Scope | Exit criteria | Status |
|---|---|---|---|---|
| 1 | Safety | Root-cause the 5 REAL collisions; direct LiDAR/radar AEB backup; RSS envelope | 0 collisions on 36 routes | RSS landed (1f55616, fix 9599a6c); collisions not re-measured |
| 2 | Localization | EKF init after GNSS settle, innovation gating + reseed, LiDAR scan-to-map | median max\|e_y\| <= 0.3 m, no route > 1 m | Landed (1f55616): EKF error 0.6-1.9 m -> 0.02-0.20 m on smoke |
| 3 | Lane perception + speed | Learned lane U-Net, ROI/tracked search, LiDAR curb matching; GPU/parallel loop | loop p99 < 45 ms | U-Net IoU 0.813, parallel/async loop (c4d5bb2); p99 not yet met |
| 4 | Full usage | VRU + lead-brake in REAL, in-lane gating, A* route planner fix (17/40 ok), occupancy, lane change with adjacent objects | features run in REAL on CARLA | Adapters landed (c4d5bb2); not all validated |
| 5 | Evaluation | SIM + REAL on 36 routes (2-3 seeds), holdout once, README update | table published | Suite running (suite_final) |
| 6 | Dev throughput | Frozen-NPC fix, second CARLA (12 GB VRAM limit) or PC B | reliable, faster runs | NPC revive landed (c4d5bb2); 2nd server OOM |

## Work stream 2 - Real-car technology gaps (10)

| # | Gap | Component | Status |
|---|---|---|---|
| 1 | BEV fusion | late-fusion BEV occupancy (LiDAR + detections) | Landed opt-in (c4d5bb2); no camera BEV network |
| 2 | LiDAR 3D detection | PointPillars fine-tuned on CARLA | Landed: recall car 0.66, ped 0.91, centre err ~0.2 m |
| 3 | Learned lanes | U-Net ResNet-18 | Landed: val IoU 0.813 |
| 4 | LiDAR localization | small_gicp scan-to-map + KISS-ICP opt | Landed |
| 5 | Surround cameras | multi-camera + map lane change | Partial (LaneChangeTable, wide-objects) |
| 6 | Learned prediction | MTR-lite | Landed: ADE 1.395 m (IDM/CTRV 1.726 m) |
| 7 | Traffic-light model | ResNet-18 classifier | Weak (crop data); classical strip reader in use |
| 8 | Sensor sync | timestamps + LiDAR de-skew | De-skew not enabled (no gain) |
| 9 | GPU real-time | parallel + async loop; TensorRT pending | p99 target not met |
| 10 | Formal safety | Python RSS | Landed |

## Work stream 3 - Repository clean-up (enterprise grade, 7 items)

Starts after the current evaluation run finishes (avoid conflicts in `adas/`).

| # | Item | Target |
|---|---|---|
| 1 | Separate legacy | move `src/`, `tests/`, `dsunet_training/`, `telemetry/`, `main.py` to `legacy/` |
| 2 | Packaging | `pyproject.toml` for `adas`, extras `[sim,real,train,dev]`, `uv.lock` |
| 3 | CI | ruff, mypy, `pytest adas/tests`, identity/parity, pre-commit |
| 4 | Config files | `configs/stack/sim.yaml`, `configs/stack/real.yaml` instead of long `--so-opt` flags |
| 5 | Split large files | `sensor_only.py` (1.2k lines) -> sensors / estimation / objects / lights |
| 6 | Model registry | `models/manifest.yaml` (URL, sha256, license, metrics) |
| 7 | Hygiene | remove duplicate `agent/`, committed run outputs |

## Work stream 4 - C++ / Rust migration

See `CPP_RUST_MIGRATION.md`: phases 0 (foundation, together with stream 3) to 6 (native runtime).
Phase 1 (lane + PointPillars on TensorRT C++) is the first performance step.

## Order

1. Finish stream 1 step 5 (current evaluation) -> publish SIM vs REAL table.
2. Stream 3 + migration phase 0.
3. Migration phase 1 (closes the loop p99 gap) and stream 1 steps 1, 4.
4. Remaining migration phases; repeat full evaluation after each default flip.
