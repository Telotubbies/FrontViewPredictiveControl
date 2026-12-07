# Open Failures and Command Center Implementation Plan

> **For agentic workers:** use subagent-driven-development. Each task is one implementer and one review.

**Goal:** close the five known failures, or show with numbers why one cannot be closed, and check the RViz command center in a real drive.

**Architecture:** offline evidence first, then the smallest opt-in change, then a CARLA re-test on PC B. Tasks A to E own separate files. Wiring into shared files waits for the agents that own them.

**Tech Stack:** Python, numpy, scipy, OSQP, CARLA 1.0, ROS 2 Jazzy, RViz 2.

**Spec:** the user's request of 2026-12-03, `docs/project_design/MAP_LOCALIZATION_SLAM_DESIGN.md` sections 9 and 11, `REQUIREMENTS_TRACE.md`. The command-center build itself is `2026-12-03-command-center.md`.

## Global Constraints

- `rules.md` and `parallel.md` in `.superpowers/sdd/2026-12-03-command-center/` apply: no commits, no edits outside `adas/`, opt-in behaviour, bit-identical baseline with flags off.
- Acceptance numbers are never relaxed. A failure that remains is reported with its numbers.
- A threshold tuned on some seeds or routes is judged on others. Both results are reported.
- Every added threshold is labelled PROPOSED.

## Status before this plan

| Item | Measured now | Target |
|---|---|---|
| Station +0.5 m | degraded <= 0.3 s: 0/30; MRM <= 1.0 s: 8/30; false MRM 0/90 | 30/30, 30/30, 0 |
| Camera lane keeping | 2 of 6 routes complete; worst \|e_y\| 1.79 m | all complete, \|e_y\| <= 0.70 m |
| Lateral jerk, 0.5 s mean | full matrix: 17 of 66 checks fail, all on Town10; validation: 41 fail | <= 5 m/s^3 |
| Sudden cyclist, 60 km/h | hits at 3.42 m/s; the 40 km/h case stops with 0.00 m gap | no collision |
| Warning sound | WAV after the run only | audible on PC A during the drive |

## Task A: station fault detection (M9)

**Files:** `adas/safety/loc_monitor.py`, `adas/tests/test_loc_monitor.py`.

- [ ] Record per-tick residuals of seeds 0-29 (tuning). Keep seeds 30-59 for the judgement.
- [ ] Compute the best achievable delay from the range noise and the number of landmarks per tick, for comparison with 0.3 s.
- [ ] Compare a short window, a CUSUM and two windows together on the same residuals; choose by delay at zero false alarms.
- [ ] Write the failing test: a +0.5 m range step trips `M9:bias` within 0.3 s; 90 nominal runs stay silent.
- [ ] Implement the winner. Run `python -m adas.localization.acceptance` on both seed sets. Curvature and lateral faults must stay 30/30.

## Task B: lateral jerk

**Files:** the root cause decides; expected `adas/features/speed_planner.py`, `adas/safety/envelope.py` and their tests. `adas/compliance/checks.py` is read only.

- [ ] From the stored `run.npz` files, split each worst window into path curvature, speed, steering and sensor noise.
- [ ] State the cause with numbers, and whether the map itself demands more than 5 m/s^3 at the driven speed.
- [ ] Write a failing surrogate test that shows the same cause, then fix it: speed planned from d(kappa)/ds, if that is the cause.
- [ ] The change is opt-in. CARLA matrix re-test in Task G.

## Task C: camera lane keeping

**Files:** `adas/perception/lane_cam.py`, `adas/carla_bridge/lane_eye.py`, `adas/tests/test_lane_cam.py`.

- [ ] Controller records camera frames with truth on tuning routes and on hold-out routes.
- [ ] Classify the errors: wrong branch, curb, no paint, pitch, junction.
- [ ] Fix the largest class first. Report e_y error rms, max and availability, before and after, on both route sets.
- [ ] A confidently wrong lane must become "no lane". Detector time must not grow.

## Task D: sudden cyclist

**Files:** create `adas/features/vru_caution.py`, `adas/tests/test_vru_caution.py`.

- [ ] Show from the run data when the cyclist is first measurable, and the highest speed from which braking alone avoids contact.
- [ ] `caution_speed(...)`: a speed cap when a narrow road user stands or moves near the lane edge ahead. No cap for parked cars.
- [ ] Wiring in `pipeline.py` follows Task 2 of the other plan; it is opt-in.
- [ ] If the cyclist is not visible early enough in the scenario, report that instead of changing the scenario.

## Task E: live sound

**Files:** create `adas/ros/sound.py`, `adas/tests/test_sound.py`; later one line each in `adas/viz/live_link.py` (header key `tone`) and `adas/ros/live_node.py`.

- [ ] Tones match `adas.hmi.cluster.TONES`, checked by a test. Playback through `ffplay` and WSLg.
- [ ] Silence when the link drops or the header has no `tone`; a dead player never stops the viewer.

## Task F: RViz command center check

| Request | Check |
|---|---|
| New layout | RViz screenshot of a live drive, read at 100 %; no overlap, no cut text |
| Auto-drive display | ego lane, planned path, objects, light and stop line appear in the 3D view at the right place |
| Readable names | every log column shown has a label in `labels.py`; no raw key on screen |
| Full command center | driving, rules, localization, perception, safety, trends and events are all visible without a click |
| Old recordings | `town10.bin` plays; missing fields read "no data" |

- [ ] Render the panels offline and look at every PNG.
- [ ] Replay `town10_lapfix.bin`, then a live drive. Keep both screenshots.

## Task G: integration and CARLA re-test (controller)

- [ ] Full suite, bit-identity (51 runs), pyflakes, line endings.
- [ ] Town10 drive with `--lights`; the car stops at red, goes on green and keeps its gap at s = 712 m.
- [ ] Campaigns: jerk matrix, VRU cases, camera routes (tuning and hold-out).
- [ ] Update `REQUIREMENTS_TRACE.md`, the design document section 11 and `adas/hmi/README.md` with measured results.

## Review Focus

- M9 under landmark blackout or clutter: no false MRM.
- Lateral-jerk speed cap with a noisy map curvature: no phantom braking.
- Caution cap with a pedestrian walking along the pavement: slows, does not stop.
- Camera loses paint in a junction: hands over, does not follow a curb.
- Sound when the tone changes every tick: no backlog of old tones.
