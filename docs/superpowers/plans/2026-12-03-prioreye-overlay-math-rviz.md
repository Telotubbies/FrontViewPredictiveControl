# PriorEye Overlay + Math and RViz Recording: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** APPROVED 2026-12-03 (live view on PC B, executed by Sonnet subagents). Revised the same day from replay to live.

**Goal:** While a CARLA run drives, show camera overlay, LiDAR, scene and every logged parameter live in RViz on PC B, and record the stream there.

**Architecture:** `run_carla --live HOST` (PC A or B) hands each tick to a background thread that draws the overlay and sends one message over TCP. A ROS 2 node on PC B, run with the system Python, publishes it for RViz and can record or replay the raw stream. ROS never enters the control process.

**Tech Stack:** adas venv (numpy, scipy, Pillow, carla 1.0); PC B: Ubuntu 24.04, ROS 2 Jazzy, system python3 (numpy 1.26.4, Pillow 10.2.0).

**Spec:** the user request of 2026-12-03 and the decisions below. There is no separate spec document.

## Decisions and assumptions

| # | Decision | Source |
|---|---|---|
| A1 | "PC B" records and displays. It is taken to be the 3080 Ti host `tg@192.168.110.104` (this PC's SSH key is named `pcA-sacprius`) | User answer; the machine identity is **inferred** |
| A2 | The view is live on ROS 2 | User answer |
| A3 | No install on PC B: rviz2, rclpy and the message packages are there. rosbag2 and rqt-plot are not, so the node records the raw stream itself | Checked 2026-12-03 |
| A7 | Copy PriorEye code and edit it where possible, instead of writing it new | User answer |
| A4 | Port the formulas only. `navsim` and `nuplan` are not added as dependencies | Design choice |
| A5 | PriorEye's learned memory module is out of scope: it needs street-view embeddings and trained weights | Design choice |
| A6 | PDM collision, TTC and progress scores are not ported: `adas/sim/metrics.py` already measures collision and TTC, and PDM's versions need nuPlan maps | Design choice |

## Global Constraints

- New code goes in `adas/` only. `src/` is not modified. `adas/` is untracked and is not committed, so tasks have no commit step.
- Outputs go to `B:\06_Media\ADAS_CommandCenter`; no project code on drive B.
- `adas/` frame: CARLA left-handed, x forward, y right, yaw clockwise. ROS frame: x forward, y left, yaw counter-clockwise. Convert once, in the ROS node.
- SI units, 20 Hz (dt = 0.05 s). Frozen dataclasses. Files ≤ 400 lines where practical, functions ≤ 50.
- `run_carla.py` (479 lines) and `bridge.py` (492) are already over 400: put new logic in new files.
- Each file with ported code names PriorEye, its source file and Apache-2.0 in the header, and states that it was changed. A copy of PriorEye's `LICENSE` goes to `adas/third_party/PRIOREYE_LICENSE`.
- PC B: only `~/fvpc_adas`, `~/fvpc_adas_venv` and `/tmp/fvpc_*` may be written. Never touch `~/sacprius*`, other users' processes or other CARLA servers. No sudo, no apt.
- ROS isolation on PC B: `ROS_DOMAIN_ID=42`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` (RViz runs under another user, where shared memory can fail).
- Test command, from the repo root: `C:\Users\Gigabyte\.venvs\fvpc_adas\Scripts\python -m pytest -c adas/pytest.ini --rootdir=. adas/tests/<file>`
- Baseline on 2026-12-03 for the full adas suite: 717 passed, 1 skipped, 1 xfailed, about 6 minutes.

## Review Focus

1. PC B is slow or disconnects mid-run: the control loop never blocks; messages are dropped and counted, and the run finishes (Task 3).
2. A sensor frame is dropped: that message has no image, never an image from another tick (Task 3).
3. A polyline or box crosses behind the camera: it is clipped, not drawn mirrored (Task 1).
4. NaN or inf, such as `gap` without a lead: stays NaN on the topic, and the text shows `-` (Task 4).
5. Malformed or oversized input on the TCP port: the node drops that client and keeps running (Task 4).

## Files

| File | Responsibility |
|---|---|
| `adas/viz/camera_math.py`, `adas/viz/overlay.py` | Projection and drawing |
| `adas/sim/comfort.py` | PriorEye comfort bounds on a `RunLog` |
| `adas/carla_bridge/sensors.py` | Camera and LiDAR rig, frames matched by CARLA frame id |
| `adas/viz/live_link.py` | Message format and the background sender |
| `adas/ros/live_node.py`, `adas/ros/adas.rviz`, `adas/ros/start_rviz.sh` | PC B: TCP to ROS topics, record, play, RViz layout |

---

### Task 1: Camera projection and overlay

**Files:** Create `adas/viz/camera_math.py`, `adas/viz/overlay.py`, `adas/third_party/PRIOREYE_LICENSE`. Test: `adas/tests/test_overlay.py`.

**Source:** PriorEye `navsim/visualization/camera.py`, `_transform_points_to_image`. Do not copy `np.int`: numpy 2 removed it.

**Interfaces (produces):**
- `intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray` (3x3; `f = width / (2 tan(fov/2))`)
- `world_to_optical(pts: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray` (n,3). `cam_to_world` is the 4x4 from CARLA `Transform.get_matrix()`. Optical axes: x = CARLA y, y = -CARLA z, z = CARLA x.
- `project_polyline(pts_optical: np.ndarray, K: np.ndarray, near: float = 0.1) -> list[np.ndarray]` (pixel segments, each (2,2), clipped at `near`)
- `draw_overlay(img: PIL.Image.Image, K, cam_to_world, row: dict, path: Path, ground_z: float) -> PIL.Image.Image` (a new image)

- [x] **Step 1: Write the failing tests**

```python
def test_point_on_axis_hits_image_centre():
    K = intrinsics(800, 600, 90.0)
    seg = project_polyline(world_to_optical(np.array([[10., 0, 0], [20., 0, 0]]), np.eye(4)), K)
    assert seg[0] == pytest.approx(np.array([[400., 300.], [400., 300.]]))

def test_right_and_up_in_carla_are_right_and_up_in_the_image():
    K = intrinsics(800, 600, 90.0)
    seg = project_polyline(world_to_optical(np.array([[10., 1., 1.], [10., 2., 1.]]), np.eye(4)), K)
    assert seg[0] == pytest.approx(np.array([[440., 260.], [480., 260.]]))

def test_segment_crossing_the_camera_plane_is_clipped_not_mirrored():
    K = intrinsics(800, 600, 90.0)
    seg = project_polyline(world_to_optical(np.array([[-5., 1., 0], [5., 1., 0]]), np.eye(4)), K)
    assert len(seg) == 1 and np.all(seg[0][:, 0] > 400.0)

def test_segment_fully_behind_is_dropped():
    pts = world_to_optical(np.array([[-5., 0, 0], [-1., 0, 0]]), np.eye(4))
    assert project_polyline(pts, intrinsics(800, 600, 90.0)) == []
```

- [x] **Step 2:** Run the file. Expected: import error.
- [x] **Step 3:** Implement `camera_math.py`.
- [x] **Step 4:** Implement `draw_overlay` with `PIL.ImageDraw`. Draw `boundary_polylines(path)` from 0 to 60 m ahead, the centreline, each actor as a 1.6 m high wire box from `actor_box`, and one text block: `state`, `v`, `v_target`, `e_y`, `delta_cmd`, `a_cmd`, `gap`, `aeb`, `acc`, `ldw`. Mark the flat-road limit in code: `# shortcut: road drawn flat at ground_z, use map heights when slopes matter`.
- [x] **Step 5:** Add `test_draw_overlay_changes_pixels_and_keeps_input` on a black 800x600 image with `tracks.straight(100.0)`. Run the file. Expected: all pass.

### Task 2: PriorEye comfort math

**Files:** Create `adas/sim/comfort.py`. Test: `adas/tests/test_comfort.py`.

**Source:** PriorEye `pdm_comfort_metrics.py`. Bounds, copied exactly:

| Signal | Bound |
|---|---|
| longitudinal acceleration | -4.05 to 2.40 m/s² |
| lateral acceleration | ±4.89 m/s² |
| jerk magnitude | 8.37 m/s³ |
| longitudinal jerk | ±4.13 m/s³ |
| yaw rate | ±0.95 rad/s |
| yaw acceleration | ±1.93 rad/s² |

**Interfaces:** Consumes `RunLog` columns `a`, `a_y`, `r` and `log.dt`. Produces `check_comfort(log: RunLog, cfg: ComfortConfig = ComfortConfig()) -> list[Check]`, six items in table order, using `Check` from `adas.sim.metrics`.

- [x] **Step 1: Write the failing tests.** The helper `_log(a, a_y, r)` builds a 20 Hz `RunLog`.
  - `test_constant_speed_passes_all_six`: 100 zero rows, so all six are `ok`.
  - `test_hard_brake_fails_only_longitudinal_accel`: constant `a = -5.0`; only that check is not `ok`.
  - `test_jerk_matches_a_ramp`: `a = 5.0 * t` for t in [0, 0.4]; longitudinal jerk is not `ok`, and its detail contains `5.00`.
  - `test_short_run_is_inconclusive`: 5 rows; every check has `inconclusive=True` and `ok=False`.
- [x] **Step 2:** Run. Expected: import error.
- [x] **Step 3:** Implement with `scipy.signal.savgol_filter`, `polyorder=2`. PriorEye's window lengths are sample counts at its own rate, so define the window in seconds in `ComfortConfig`: `window_s = 0.35`, which is 7 samples at 20 Hz. Use `deriv=1, delta=log.dt` for jerk and yaw acceleration. Jerk magnitude is the derivative of `hypot(a, a_y)`. Fewer rows than the window means inconclusive.
- [x] **Step 4:** Run. Expected: 4 pass.

`check_comfort` is reported separately. It is not added to `evaluate_run`, so existing pass/fail results do not change. It reads CARLA or surrogate truth signals, so results are simulation evidence only.

### Task 3: Sensors and live sender

**Files:** Create `adas/carla_bridge/sensors.py`, `adas/viz/live_link.py`. Modify `adas/carla_bridge/run_carla.py` (`_drive`, `run`, `main`; keep the additions minimal). Test: `adas/tests/test_live_link.py`.

**Interfaces (produces):**
- `SensorConfig` (frozen): camera 1280x720, fov 90, at x=1.5 z=1.6 m; LiDAR 32 channels, 80 m, 600000 points/s, `rotation_frequency` = 1/dt, at x=0 z=2.0 m
- `FrameBuffer.put(frame, data)`, `FrameBuffer.take(frame, timeout_s=2.0)`: drops older frames, keeps future ones, returns `None` on timeout (the caller counts and logs it)
- `SensorRig(sess, cfg)`: `take(frame) -> SensorFrame | None`, `close() -> tuple[str, ...]`. `SensorFrame` holds the RGB array, LiDAR float32 (n,4) in the CARLA sensor frame, and both `*_to_world` 4x4 matrices captured with the data
- Message: 4-byte big-endian header length, UTF-8 JSON header, then blobs. `header["blobs"]` is `[[name, nbytes], ...]`, with names `cam` (JPEG with overlay) and `lidar` (raw float32). `pack(header, blobs) -> bytes`
- Header: `seq`, `t`, `ego` [x, y, z, yaw], `actors` (a list of 4x2 ground corners from `actor_box`), `road` (polylines, on seq 0 and every 20th message), `values` (the last value of every `run_log.rows` column except `actors` and `lm_obs`; numpy scalars become Python ones), `lidar_to_world` (4x4 or null). Everything in the CARLA frame, SI.
- `LiveSender(host, port, path)`: `submit(row, ego_pose, frame)` never blocks (a queue of 4, drops the oldest, counts drops). Its thread draws, encodes and sends, with a 2 s socket timeout. A connection error is logged and reconnection is tried at most once per second. `close()` flushes for at most 2 s and returns `(sent, dropped)`
- CLI: `--live HOST[:PORT]`, default port 5600. Without it, no sensor is spawned and behaviour is unchanged.

**Frame rule:** the state read in iteration k is that of the current snapshot, so take the sensor frame with that snapshot's id, right after `_log_tick` and before `world.tick()`. Iteration 0 may have no sensor data: do not wait for a frame older than the sensors.

- [x] **Step 1:** Write failing tests, no CARLA: `take` returns the requested frame and drops older ones; `take` returns None on timeout; a future frame is kept; `pack` round-trips header, NaN and blobs; `submit` returns in under 50 ms with no server and counts drops; a localhost server receives the messages; every `RunLog` column except the two is in `values`.
- [x] **Step 2:** Run, see them fail, implement, run until they pass.
- [x] **Step 3:** Close the rig and the sender in the `finally` that closes the VRU, before the session closes, and log cleanup errors the same way.
- [x] **Step 4:** Run `test_carla_bridge.py` and `test_carla_stack.py`. Expected: no new failures.

### Task 4: ROS 2 node and RViz on PC B

**Files:** Create `adas/ros/live_node.py` (stdlib, numpy, Pillow and ROS only, no `adas` import), `adas/ros/adas.rviz`, `adas/ros/start_rviz.sh`. Check: `live_node.py --self-check` on PC B.

**Interfaces:** Consumes the Task 3 message. Converts CARLA to ROS: y and yaw negated; 4x4 as `S @ M @ S`, `S = diag(1,-1,1,1)`; LiDAR points y negated. Fixed frame `map`; TF `map -> base_link`, `map -> lidar`.

| Topic | Type |
|---|---|
| `/tf` | `tf2_msgs/TFMessage` |
| `/adas/road`, `/adas/ego`, `/adas/actors`, `/adas/params_text` | `visualization_msgs/MarkerArray` |
| `/adas/lidar` | `sensor_msgs/PointCloud2` |
| `/adas/camera/overlay` | `sensor_msgs/Image` rgb8 (decoded, since PC B has no compressed transport plugin) |
| `/adas/num/<column>`, `/adas/str/<column>` | `std_msgs/Float64`, `std_msgs/String` |

- CLI: `--bind` (default 127.0.0.1), `--port 5600`, `--record FILE` (appends raw messages; refuses an existing file; stops recording, with an error log, below 20 GB free), `--play FILE` (replays at the recorded `t`), `--self-check`
- Limits: header ≤ 1 MB, blobs ≤ 32 MB in total, JSON only, never pickle
- `params_text` shows every value, in columns beside the ego, and stale actor markers are deleted

- [x] **Step 1:** Write `--self-check` first: send two messages plus one malformed message through a real localhost socket, subscribe, and assert the counts, a NaN value, the y flip of a right-side actor and LiDAR point, and that record then play gives the same messages. See it fail, then implement.
- [x] **Step 2:** Copy `adas/ros/` to `~/fvpc_adas/adas/ros/` and run it there under the isolation variables. Expected: `self-check ok`.
- [x] **Step 3:** Run RViz under Xvfb on an unused display with the layout, play a synthetic recording, and take a screenshot if a tool for it exists. Report RViz errors. Stop everything that was started.

### Task 5: Live end-to-end run

- [x] **Step 1:** Sync `adas/` to `~/fvpc_adas`. Start CARLA on PC B only if port 2000 is free and the GPU is idle. Run the node with `--record /tmp/fvpc_live_smoke.bin`, then a 10 s `run_carla --npc 3 --live`.
- [x] **Step 2:** Check the message count (200 minus reported drops), that image and LiDAR are present, and the wall time per tick. Run the same without `--live` and compare `e_y` and `v`; report any difference.
- [x] **Step 3:** Look at one overlay image: lane lines lie on the road and boxes on the cars. Stop the processes that were started, by PID.

### Task 6: Full check

- [x] **Step 1:** Full adas suite: the baseline plus the new tests, 0 failed.
- [x] **Step 2:** A fresh reviewer, and `opencode` (`-m opencode-go/deepseek-v4.1-flash`), review the new files. Verify each finding before acting.

## Execution notes (2026-12-03)

- All tasks were run. The boxes were ticked in one go at the end, not step by step.
- Changed from the plan: parameters are an image table on `/adas/params` (floating 3D text was unreadable); the traffic manager default port is server port + 6100 (the server's own port fails on a shared host).
- Not done: the opencode review (monthly usage limit reached); one Sonnet reviewer did the review.
- MPC timing test (`test_solve_time_p99_under_5ms`) is flaky on PC A (i5-13500). One full run failed (p99 8.7-10.4 ms); after shortening the waits in `test_live_link.py` the last full run gave 740 passed, 1 skipped, 1 xfailed, but `test_live_link.py` + `test_mpc.py` alone still failed 1 of 3 runs (p99 9.2 ms). Pinned to P-cores p99 is 1.0-3.5 ms, to E-cores 3.7-9.6 ms, so core scheduling is the likely cause. The 5 ms limit was not changed and no process pinning was added.
- PC B = 3080 Ti (192.168.110.104), confirmed by the user. CARLA and the driver run there, RViz runs on PC A (WSL Ubuntu-24.04, ROS 2 Jazzy, SSH reverse tunnel on port 5600): `adas/ros/pc_a_view.sh` and `adas/ros/pc_b_run.sh`.
- Real CARLA data from B to A, 3 runs of 20 s (Town04_Opt): 400/400 messages each, no seq gaps, 399 camera and 399 LiDAR. nominal: max|e_y| 0.042 m. `--lead-brake 10`: FCW, ACC stops, min gap 3.6 m, no collision. `--vru pedestrian`: AEB FULL 0.8 s after FCW, min gap 4.0 m, no collision. One run each. Data: `B:\06_Media\ADAS_CommandCenter\pcb_to_pca_2026-12-03`.
