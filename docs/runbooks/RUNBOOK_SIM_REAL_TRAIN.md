# Operations Runbook: SIM, REAL, and Training

> **Provenance:** Created per [SDLC.md](../process/SDLC.md) §14 (Operations), §8 (Validation), and §9 (MLOps). Grounded in [gpu_profile.sh](../../scripts/gpu_profile.sh), [leaderboard.py](../../adas/eval/leaderboard.py), [collect.py](../../adas/train/collect.py), [lidar_det.py](../../adas/train/lidar_det.py), [lane_seg.py](../../adas/train/lane_seg.py), [trajectory.py](../../adas/train/trajectory.py), [build_lidar_map.py](../../adas/localization/build_lidar_map.py), and [TRAINING.md](../design/TRAINING.md).

## 1. Hardware & Environment

- **GPU:** NVIDIA RTX 3080 Ti (12 GB VRAM).
- **Simulator:** CARLA 1.0 at `~/carla/Carla-1.0/Carla-1.0-Linux-Shipping`.
- **External Storage (outside git):**
  - Datasets: `~/fvpc_data/` (keep `< 100 GB`; clean `pip`/`uv` caches periodically).
  - Weights: `~/fvpc_models/`.

## 2. GPU Lock & Power Profile (12 GB VRAM Discipline)

1. **Always check GPU state before starting a job:**
   ```bash
   nvidia-smi
   bash scripts/gpu_profile.sh status
   ```
2. **One CARLA server per GPU:** Never launch a second CARLA server on the same 12 GB GPU (causes OOM).
3. **Training vs. CARLA:** Stop CARLA before running model training (`lidar_det.py`, `lane_seg.py`, `trajectory.py`).
4. **Apply the 200 W efficiency/latency profile** (`best` = 200 W PL, +165 MHz VF offset, 210–1740 MHz clock lock; winner of 8-pattern sweep in [gpu_profile.sh](../../scripts/gpu_profile.sh)):
   ```bash
   sudo bash scripts/gpu_profile.sh best
   ```
   To restore stock 350 W clocks: `sudo bash scripts/gpu_profile.sh reset`.

## 3. Starting CARLA 1.0

Always run CARLA off-screen, without sound, at Low quality:

```bash
setsid nohup ~/carla/Carla-1.0/Carla-1.0-Linux-Shipping \
  -RenderOffScreen -nosound -quality-level=Low \
  > ~/carla_server.log 2>&1 < /dev/null &
```

- **Frozen-NPC mitigation:** Restart the CARLA server every few evaluation runs (see [INCIDENTS.md](INCIDENTS.md)).

## 4. Running SIM & REAL Evaluation

Configs in [leaderboard.py](../../adas/eval/leaderboard.py) are **SIM** and **REAL** only:
- `SIM`: truth-assisted perception upper reference.
- `REAL`: sensor-only + offline HD map (`--sensor-only` + `--so-opt` flags).

### Smoke Suite (4 routes) or Full Suite (36 non-holdout routes)

```bash
# Run in background with setsid nohup; log under the run directory
mkdir -p runs/eval_YYYYMMDD
setsid nohup python -m adas.eval.leaderboard run \
  --routes adas/eval/routes_v1.json \
  --out runs/eval_YYYYMMDD \
  --host 127.0.0.1 \
  > runs/eval_YYYYMMDD/run.log 2>&1 < /dev/null &

# Summarize results
python -m adas.eval.leaderboard summarize \
  --routes adas/eval/routes_v1.json \
  --out runs/eval_YYYYMMDD
```

- **Holdout rule:** Never tune on the 4 `holdout: true` routes (`Town03_s10`, `Town04_s60`, `Town05_s20`, `Town10_s20`). Run them only at release (G6).

## 5. Offline Data Collection & LiDAR Map Building (CARLA Running)

### Multi-task Data Collection (`adas/train/collect.py`)
`collect.py` automatically excludes all spawns used by `adas/eval/routes_v1.json` (including holdout routes):

```bash
python -m adas.train.collect \
  --map Town03_Opt --seed 101 --seconds 120 \
  --out ~/fvpc_data/det/Town03_s101
```

### Offline LiDAR Map (`adas/localization/build_lidar_map.py`)
Builds voxel-downsampled (0.25 m) point-cloud maps per town into `~/fvpc_data/lidar_maps/`:

```bash
python -m adas.localization.build_lidar_map Town03_Opt
```

## 6. Model Training (Stop CARLA First)

Confirm `nvidia-smi` shows CARLA is stopped before launching training:

```bash
# 1. PointPillars 3D LiDAR detector
python -m adas.train.lidar_det train \
  --data ~/fvpc_data/det/* \
  --init ~/fvpc_models/pointpillars/kitti_epoch_160.pth \
  --out ~/fvpc_models/pointpillars/carla_ft.pth \
  --epochs 12

# 2. Lane U-Net ResNet-18
python -m adas.train.lane_seg train \
  --data ~/fvpc_data/det/* \
  --out ~/fvpc_models/lane/unet_r18.pth \
  --epochs 12

# 3. MTR-lite trajectory prediction
python -m adas.train.trajectory train \
  --data ~/fvpc_data/det/* \
  --out ~/fvpc_models/pred/mtr_lite.pth
```

After training, evaluate on the fixed drive-split validation set and run the 4-route CARLA smoke suite before updating [models/manifest.yaml](../../models/manifest.yaml) ([SDLC.md](../process/SDLC.md) §9).
