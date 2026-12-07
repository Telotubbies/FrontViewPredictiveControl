# Training and data for the REAL-config models

Rules: no reinforcement learning; truth (actor boxes, tracks, semantic tags, light state) only as offline labels;
spawns and weather differ from the eval routes; holdout routes (`holdout: true` in `adas/eval/routes_v1.json`)
are never collected from, tuned on or evaluated for tuning; train/val split by DRIVE (every 5th drive is validation).

## Data recipe (`adas/train/collect.py`)
One drive = TM autopilot ego in traffic (default 40 NPC vehicles, 25 pedestrians), one weather preset, one spawn that
is not a spawn of any eval route. Per 5 Hz record: LiDAR scan + 3D boxes (sensor frame), front RGB, HD-map lane
centre lines, traffic-light head boxes + state; per 20 Hz tick: pose and velocity of every actor (trajectory
prediction). Output `~/fvpc_data/<task>/<town>_s<seed>/`.

## LiDAR map (`adas/localization/build_lidar_map.py`)
Whole-town sweep: the ego is teleported along `generate_waypoints(5 m)` of all driving lanes without traffic;
scans are merged with the true sensor pose and voxel-downsampled (0.25 m). 1.1-3.5 M points per town, 20-60 s each.

## Models

All numbers are on held-out validation drives (never the 4 holdout routes). Truth is used only as offline labels.

| Model | Init | Data | Result |
|---|---|---|---|
| PointPillars (`pointpillars/carla_ft.pth`) | zhulf0804 KITTI epoch 160 (MIT) | 24 CARLA drives, walkers oversampled 4x, BN frozen, lr 1e-4, 12 epochs (run crashed in epoch 12 with a CUDA assert; best checkpoint kept) | precision 0.64, recall 0.67 (car 0.66, pedestrian 0.91), centre error 0.19 m |
| Lane U-Net R18 (`lane/unet_r18.pth`) | ImageNet ResNet-18 | semantic-camera tag 24 labels | val IoU 0.813 (12 epochs) |
| MTR-lite trajectory (`pred/mtr_lite.pth`) | scratch | HD-map lanes + tracked histories | ADE 1.395 m vs 1.726 m for IDM/CTRV |
| Traffic-light CNN (`light/resnet18.pth`) | ImageNet | 261 clean red crops | not usable (predicts "none"); not enabled, the classical strip reader stays |

LiDAR map recipe: `python -m adas.localization.build_lidar_map TOWN` teleports the ego along `generate_waypoints(5)` driving lanes with no NPCs and physics off, merges scans with the true sensor pose and voxel-downsamples at 0.25 m. The map is an offline artefact (`~/fvpc_data/lidar_maps`).
