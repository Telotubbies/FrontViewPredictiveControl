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
Filled in as each model is trained (metrics on the validation drives).
