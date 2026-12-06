# Command Center, Traffic Lights and Driving Rules Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: subagent-driven-development. One Sonnet implementer per task, one at a time, one reviewer per task.

**Goal:** The CARLA city drive obeys traffic lights, does not lose its lead on a looping route, reports driving-rule status, and RViz shows it all as an autonomous-driving command center with readable names.

**Architecture:** Simulator truth enters only through `adas/carla_bridge/world.py` -> `WorldObs`; the pure stack decides; `adas/viz/live_link.py` sends a JSON header to `adas/ros/live_node.py`, which draws RViz markers and panels. A camera traffic-light classifier runs next to the truth and is logged only.

**Tech stack:** Python 3.11, numpy, pytest, Pillow, CARLA 1.0, ROS 2 Jazzy (RViz2).

**Spec:** the user's requests of 2026-12-03: "design layout ใหม่ และให้มันจับ lane ไฟแดง design viz ให้เหมือน auto drive and rule for driving and rename of parameter for easy to understand"; "ขอ full command center"; "plan and สั่ง sonnet ทำ callskill". No separate spec document exists.

## Global Constraints

- Change files only under `adas/`. Never touch `src/`, `E:\04_Simulation\SAC_Prius_AD`, or PC B (the controller handles PC B). Do not read or copy old `src/` code.
- No git commit, branch, stash, checkout or add. `adas/` is untracked: a lost edit cannot be recovered from git.
- Signs: `e_y > 0` right of the path, `delta > 0` right, SI units, CARLA frame (y right) in `adas/`; `live_node.py` negates y and yaw.
- New stack behaviour is opt-in; with it off every existing surrogate run column stays bit-identical and the RNG draw order does not change. New `WorldObs`/`StackConfig`/`StackMemory`/`StackOutput` fields go last with defaults.
- Frozen slotted dataclasses, pure functions, type hints, functions under 50 lines, files under 800 lines, lines up to 110 characters, no `print` except in scripts that already print.
- Log column keys stay as they are (metrics and tests read them). Readable names are display labels.
- On-screen text is English: the WSL fonts have no Thai glyphs.
- Simulator truth must be called simulator truth. Every added threshold is "PROPOSED".
- No new dependency. `adas/ros/*.py` run on the WSL system python3 with numpy, Pillow and rclpy and do not import `adas`.
- Focused tests: `/c/Users/Gigabyte/.venvs/fvpc_adas/Scripts/python.exe -m pytest adas/tests/<file> -p no:cacheprovider -q -o addopts=` from the repo root.

## Review Focus

- A vehicle beside the path on a parallel or crossing leg must not be pulled onto the ego leg by the lap fix.
- Light turns green while the car is still braking, or while it stands: it must drive on.
- Red first seen when the car can no longer stop: no panic stop in the junction; the pass is logged as a violation.
- Two lights close together (stations 727 and 784): passing the first must arm the second.
- A recording or live sender without the new header fields: every panel still draws and says "no data".

---

### Task 1: One vehicle, one lap

**Background:** Town10 loops (lap about 734 m) and `Path.project` without a hint picks the nearest node of any lap. Logged gaps flipped between about 15 m and about 750 m; the drive hit a stopped NPC at 101 s. Cause strongly supported, not yet proven by a re-run.

**Files:** Modify `adas/road/path.py`, `adas/carla_bridge/world.py`. Test `adas/tests/test_road.py`, `adas/tests/test_carla_bridge.py`.

**Interfaces (produces):**
- `Path.stations(self, x: float, y: float, tol: float = 1.0) -> tuple[float, ...]`: ascending stations of every local minimum of the distance to the path whose distance is within `tol` of the smallest one; one entry per lap (minima closer than `_HINT_WINDOW_M` along s are the same pass; keep the nearest).
- `actor_truth(path, actor, kind=None, s_hint=None, s_ego=None)`: when `s_hint` is None and `s_ego` is given, the hint is the station in `stations()` nearest `s_ego`.
- `CarlaWorld._truth(actor, s_ego)` and `_pick_lead` pass the ego's station. The VRU keeps its planned-station hint.
- `route_signs` returns one `Sign` per lap.

- [ ] Failing tests, on a two-lap circle (R = 100 m, length about 1250 m) built the way `test_road.py` builds paths:
  - `stations` of a point on it returns two stations 2*pi*R apart (within 1 m); on a straight path it returns one, equal to `project().s` within 0.01 m.
  - `actor_truth` with a vehicle 20 m ahead of the ego gives `s_rear` about 20 m ahead, on lap 1 and on lap 2; a vehicle 20 m behind stays behind.
  - A figure where a crossing leg is 5 m away: the point on leg A returns only leg A.
  - `CarlaWorld.obs` and `_pick_lead` with fake actors (reuse the fakes in `test_carla_bridge.py`) see the near vehicle on lap 2.
  - `route_signs` puts one sign on both laps.
- [ ] Run them, see them fail, implement, see them pass. Existing `project` results must not change.

### Task 2: Stop at red and yellow

**Files:** Create `adas/planning/signals.py`, `adas/tests/test_signals.py`. Modify `adas/sim/pipeline.py`, `adas/arbitration/arbiter.py`, `adas/sim/runner.py` (`_log_tick`, constants), `adas/carla_bridge/world.py`, `adas/carla_bridge/run_carla.py`, `adas/planning/README.md`, `adas/safety/docs/ITEM_DEFINITION.md` (lines about traffic lights). Tests also in `test_carla_bridge.py`, and the arbiter's existing test file. Read `adas/tests/test_safety_docs.py` before editing the docs.
`world.py` is at 506 lines; put the light code in a new `adas/carla_bridge/lights.py`.

**Interfaces (produces):**
- `signals.py`: `class LightColor(str, Enum)`: RED, YELLOW, GREEN, UNKNOWN. `SignalObs(light_id: str, s_stop: float, color: LightColor)`. `SignalConfig(margin=2.0, a_start=1.5, a_commit=3.0, d_look=80.0)`. `SignalMemory(go_id: str = "", stopping: bool = False, last: SignalObs | None = None)`. `SignalOutput(accel: float | None, gap: float, color: LightColor, light_id: str, ran_red: bool, stopping: bool)`.
- `signal_step(obs: tuple[SignalObs, ...], s_front: float, v: float, mem: SignalMemory, cfg: SignalConfig) -> tuple[SignalOutput, SignalMemory]`. Uses the nearest light with `s_stop >= s_front` within `d_look`. Behaviour:
  - GREEN or UNKNOWN: `accel` None. UNKNOWN is simulator "Off/Unknown"; document it as a limit.
  - RED or YELLOW: `d = max(s_stop - margin - s_front, 0)`, required deceleration `v*v/(2*d)`. Start braking when it reaches `a_start`, then keep commanding `-required` (latched until green or passed). At d = 0 or v < 0.1 m/s near the line hold with `accel = -1.0`.
  - First sight of a light that is YELLOW or RED with required > `a_commit`: go (latched per light id in `go_id` until passed). The latch belongs to one continuous yellow/red phase; green clears it. A car already braking is never switched to go.
  - `ran_red` is True for exactly the one tick in which `s_front` passes `s_stop` while RED.
  - Standing car between the margin point and the line keeps holding on red.
- `ArbiterInputs.a_signal_kin: float | None = None` (last field). In ENGAGED/DEGRADED it joins `nominal` as "SIGNAL" through `kinematic_to_command`. AEB and MRM behaviour unchanged.
- `StackConfig.signals_enabled: bool = False`, `StackConfig.signal: SignalConfig`; `WorldObs.signals: tuple[SignalObs, ...] = ()`; `StackMemory.sig_mem`; `StackOutput.signal: SignalOutput`.
- Log columns: `sig_color, sig_gap, sig_id, sig_stop, sig_ran_red` (strings/float/bool; NaN gap when none), plus `solid_left, solid_right` from `obs`. Add them to `COLUMNS`.
- `lights.py`: `route_lights(path, waypoint, step=20.0, look=40.0) -> tuple[tuple[str, float], ...]` (OpenDRIVE light id, stop station), and `light_states(world, lights, s_front, d_look) -> tuple[SignalObs, ...]`, mapping `TrafficLight.get_opendrive_id()` to the light.
  - Facts probed live on Town10HD_Opt: sampling waypoints every 20 m along the path and calling `waypoint.get_landmarks_of_type(40.0, "1000001", False)` works; `Landmark.id == TrafficLight.get_opendrive_id()`; `Landmark.waypoint` projects to e_y = 0.00 on our lane; `s = q + landmark.distance` with a hinted projection; station is about the junction entry. One light can appear twice (727 and 731): keep the lowest of stations closer than 25 m per id. A lap later the same id appears again. Keep `abs(e_y) < 2.0`.
  - Waypoints along the path: walk from `waypoint` as `path_along_lane` does, so that the lights belong to our branch, not from `map.get_waypoint` at a junction.
- `run_carla --lights` sets `LoopConfig.lights: bool = False` -> `signals_enabled`.

- [ ] Failing tests for `signal_step`: green passes; red from 13.9 m/s at 80 m in a point-mass loop (dt 0.05, accel rate-limited to 2 m/s^3) stops with the front 0 to 3 m before `s_stop`, peak deceleration at most 3.2; stays stopped for 10 s; green releases; yellow at 20 m and 13.9 m/s goes, and stays "go" when it turns red, with `ran_red` True once; yellow at 45 m stops; red first seen at 10 m at 13.9 m/s goes and reports `ran_red`; second light 57 m after the first stops the car; empty tuple and `v = 0`.
- [ ] Arbiter test: SIGNAL wins over a larger SPEED/ACC demand, loses to a harder ACC demand, AEB still wins; `a_signal_kin=None` gives today's output.
- [ ] Full-stack test through `run_scenario` or `stack_step`: with the flag off `signals` are ignored; with it on the car stops, `lon_src == "SIGNAL"`, state stays ENGAGED, and it restarts after green.
- [ ] `route_lights` / `light_states` tests with fakes: duplicates merged, two laps kept, other-branch light dropped, missing light id gives UNKNOWN.
- [ ] Docs: say the CARLA bridge has an opt-in stop for red/yellow on simulator truth, no right-turn-on-red, no stop/yield signs, no junction priority. No compliance claim.

### Task 3: Read the light colour from the camera (logged only)

**Files:** Create `adas/perception/light_cam.py`, `adas/tests/test_light_cam.py`. Modify `adas/carla_bridge/lane_eye.py` or `lights.py` (whichever fits), `run_carla.py`.

**Interfaces:**
- Consumes: `SensorFrame(rgb, cam_to_world, ...)`, the projection helpers in `adas/viz/camera_math.py`, `route_lights` / `light_states`.
- Produces: `classify_light(rgb: np.ndarray, box: tuple[float, float, float, float]) -> tuple[LightColor, float]` (pixel box u0, v0, u1, v1; confidence 0..1). Bright saturated pixels are voted by hue (red, yellow, green); box under 3 px wide, outside the image or with too few lit pixels gives UNKNOWN, 0.0.
- The box comes from the map: project the corners of the light heads (`TrafficLight.get_light_boxes()`, world frame) with the camera pose. With several heads, use the one facing the ego and nearest the image centre. This is map-assisted colour reading, not object detection; say so.
- Columns `cam_sig_color` (str), `cam_sig_conf`, logged only with `--lights` and `--camera` not "off"; otherwise "" and NaN. It never enters `WorldObs.signals`. `summary` prints agreement with the simulator colour on ticks where both are known.

- [ ] Failing tests on synthetic images (dark head with one lit disc, all three colours, dark background and bright blue-sky background, 4 px and 20 px heads, plus noise), box off-image, empty box, unlit head gives UNKNOWN.
- [ ] Test the 8-corner projection with a known camera pose: the light 30 m ahead lands at the pixel computed by hand.

### Task 4: Driving rules and live payload

**Files:** Create `adas/hmi/rules_view.py`, `adas/tests/test_rules_view.py`. Modify `adas/viz/live_link.py`, `adas/tests/test_live_link.py`.

**Interfaces (produces):**
- `RuleStatus(rule: str, level: str, text: str)`, level one of `OK | WARN | VIOLATION | NA`. `rules_status(row: Mapping) -> tuple[RuleStatus, ...]`, always these five in this order:
  - `SPEED LIMIT`: limit `v_limit`; OK up to +1 km/h, WARN up to +5 km/h, VIOLATION above; NaN or missing limit is NA. Text `"42 / 50 km/h"`.
  - `TRAFFIC LIGHT`: from `sig_color`, `sig_gap`, `sig_stop`, `sig_ran_red`. VIOLATION on `sig_ran_red`; WARN on RED/YELLOW not stopping; OK on GREEN or stopping; NA with none. Text `"RED, stop in 23 m"`.
  - `FOLLOWING GAP`: `gap / v`, NA with no finite gap, gap over 100 m or v < 1; OK from 2.0 s, WARN from 1.0 s, VIOLATION below.
  - `LANE KEEPING`: from `e_y - e_y_ref`; WARN above 0.4 m, VIOLATION above 0.8 m.
  - `SOLID LINE`: distance of the body side to the line (`1.75 - 0.95 - |e_y - e_y_ref|`) on a side that is solid; VIOLATION below 0, NA when no solid column.
  - Any missing column gives NA and never raises. All limits PROPOSED.
- Live header additions (existing keys unchanged): `rules: [[rule, level, text], ...]`; `cluster: [[text, [r,g,b]], ...]`; `objects: [{"id","box","speed","lead","vru"}]` in the order of `actors` (`lead` = nearest ahead overlapping the ego corridor and under 100 m; `vru` = width under 1.2 m and length under 2.5 m); `path_ahead`: centreline points every 2 m for 60 m from the ego station; `signal`: `null` or `{"color","gap","id","cam_color","stop_line": [[x,y],[x,y]]}` (line across the 3.5 m lane at the stop station).

- [ ] Failing tests for each level and for an empty row; for the header shape, for an old row without the new columns, for JSON validity with NaN (`json.dumps` output must be readable by `json.loads`), and for road frame correctness of `stop_line` on a straight path.

### Task 5: Command center in RViz

**Files:** Create `adas/ros/labels.py`, `adas/ros/panels.py`, `adas/tests/test_panels.py`. Modify `adas/ros/live_node.py`, `adas/ros/adas.rviz`.

**Interfaces:**
- Consumes: the Task 4 header keys and `values`.
- `labels.py`: `LABELS: dict[str, tuple[str, str, str, float]]`, log key -> (group, readable label, unit, display scale). Groups `DRIVE, STEERING, BRAKING & GAP, LANE, TRAFFIC LIGHT, LOCALIZATION, WARNINGS, SYSTEM`. Every name in `run_carla.COLUMNS` + `CAM_COLUMNS` + the Task 2/3 columns is in it (a test enforces this; `actors`, `lm_obs` excepted). Examples: `e_y` "Offset from lane centre" m; `delta_cmd` "Steering command" deg; `v` "Speed" km/h; `gap` "Gap to vehicle ahead" m; `loc_nis` "Localization consistency (NIS)".
- `panels.py` (Pillow only, no ROS): `draw_hud(header)`, `draw_rules(header)`, `draw_trends(history)`, `draw_table(values)`, `draw_events(events)`, each -> `PIL.Image`; `event_step(prev_header, header) -> list[str]` (state change, AEB, red light seen, stop, rule violation, warnings) with the time.
- Topics: `/adas/hud`, `/adas/rules`, `/adas/trends`, `/adas/params`, `/adas/events` (Image); existing topics stay. Throttle the table, trends and events to 5 Hz; HUD at 10 Hz.
- 3D scene: dark background, filled lane surface (TRIANGLE_LIST), white boundaries, planned path as a wide translucent band coloured by state, ego as a car-like shape, actors as solid boxes (lead amber, VRU magenta, other grey-blue) with a speed label, stop line coloured by light, a traffic-light marker with three lamps at the stop line.
- Layout 1850 x 1000: 3D view in the middle and largest; HUD (speed, limit, state, light, next stop) above or beside it; camera at the left top, rules and events under it; trends and the readable table at the right. Generate the `QMainWindow State` with PyQt5 in WSL (`QMainWindow` with docks whose `objectName` equals the display name, `saveState().toHex()`), do not hand-edit it.
- Colour carries meaning only: green normal, amber attention, red danger, blue information; never colour alone (always a word or symbol). Text at least 14 px; the speed at least 64 px. A missing value shows "-", a missing header key "no data".

- [ ] Failing tests for the label coverage, for each panel with a full header, an old header (only the keys of `town10.bin`) and an empty one, no text overflow at the longest label and value, and for `event_step`.
- [ ] Update `live_node.py --self-check` to the new layout, and run it in WSL: `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash -c 'export ROS_DOMAIN_ID=43 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST FASTDDS_BUILTIN_TRANSPORTS=UDPv4; source /opt/ros/jazzy/setup.bash; python3 /mnt/e/FrontViewPredictiveControl/adas/ros/live_node.py --self-check'` prints `self-check ok`.
- [ ] Render every panel to a PNG in the report directory from a synthetic header, look at them, and fix what overlaps or is unreadable.

### Controller steps after Task 5

- [ ] Full test suite, surrogate bit-identity, pyflakes, final review.
- [ ] Sync PC B, drive Town10 again with `--lights`, RViz on PC A, screenshot, check stops at red and the 101 s spot; report in Thai.
