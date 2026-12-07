# Open-source components of the REAL config

REAL = the sensor-only config (cameras, LiDAR, radar, IMU, GNSS, offline HD map; no simulator truth in the
online loop). Every component below is an opt-in adapter under `adas/`, lazily imported, and its tests skip
when the package is absent. Pinned extras: `adas/requirements-real.txt`. Datasets and weights live outside git
in `~/fvpc_data` and `~/fvpc_models`. Truth from the simulator is used only as OFFLINE labels or to build maps.

| Gap | Component | Where | Repo / licence | Install | Weights / data |
|---|---|---|---|---|---|
| 4 LiDAR localisation | small_gicp GICP scan-to-map | `adas/localization/lidar_loc.py` (`ScanToMap`) | https://github.com/koide3/small_gicp, MIT | `pip install small_gicp==1.0.1` | none; point-cloud map per town built offline by `adas/localization/build_lidar_map.py` (truth pose allowed for map building only) -> `~/fvpc_data/lidar_maps/<town>.npz` |
| 4 LiDAR odometry | KISS-ICP | `lidar_loc.LidarOdometry`, `--so-opt lidar-odom` | https://github.com/PRBonn/kiss-icp, MIT | `pip install kiss-icp==1.3.0` | none |
| 10 RSS envelope | Faithful Python RSS (longitudinal + lateral safe distance, proper response) | `adas/safety/rss.py`, `--so-opt rss` | formulas of Shalev-Shwartz et al. 2017 (arXiv:1708.06374); reference lib ad-rss-lib (LGPL-2.1) is NOT used | none | none |
| 2 LiDAR 3D detection | PointPillars (pure-PyTorch port) | `adas/perception/pointpillars.py` | https://github.com/zhulf0804/PointPillars, MIT (commit 620e6b0); voxelisation and NMS re-written without nvcc ops | torch only | KITTI `epoch_160.pth` from that repo -> `~/fvpc_models/pointpillars/kitti_epoch_160.pth`; CARLA fine-tune in `adas/train/lidar_det.py` |

| 3 learned lanes | U-Net (segmentation_models_pytorch 0.5.0, ResNet-18 ImageNet encoder) fine-tuned on CARLA road-line masks | `adas/perception/lane_learned.py`, `--so-opt lane-net`, `adas/train/lane_seg.py` | https://github.com/qubvel-org/segmentation_models.pytorch, MIT; timm 1.0.15 (Apache-2.0) | `pip install --no-deps segmentation-models-pytorch==0.5.0 timm==1.0.15 torchvision==0.20.1 huggingface_hub safetensors` | `~/fvpc_models/lane/unet_r18.pth`; labels = semantic-camera tag 24 (offline). UFLDv2 / CLRNet / YOLOPv2 were not used: CLRNet needs nvcc ops, YOLOPv2 is TorchScript-only (not fine-tunable) |
| 7 traffic lights | ResNet-18 (timm) ROI-strip state classifier fine-tuned on CARLA crops | `adas/perception/light_learned.py`, `adas/train/light_cls.py` | timm, Apache-2.0 | as above | `~/fvpc_models/light/resnet18.pth`; ROI from the HD-map head position, per-light temporal filter is `sensor_only.LightFilter`. YOLO26n (ultralytics, AGPL-3.0) deliberately not used |
| 9 prediction | MTR-lite (GRU history + HD-map lane polyline encoder + 3 modes) trained from scratch on CARLA NPC tracks | `adas/prediction/learned.py`, `adas/train/trajectory.py` | own code, concept from MTR/VectorNet | torch | `~/fvpc_models/pred/mtr_lite.pth` |
| 6 sync | LiDAR motion de-skew, pose history, extrinsics | `adas/perception/sync.py`, `--so-opt deskew` | own code | numpy | none |

Security notes: sources are cloned into fresh scratch dirs and read before use; nothing from a download is executed
except through the pinned pip wheels above.
