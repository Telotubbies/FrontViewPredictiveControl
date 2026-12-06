# Master Plan: every open item in one place (2026-12-04)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (Sonnet implementers, one review per task). Steps use checkbox (`- [ ]`) syntax. This file is the index: it owns the new Wave T (the user's digital-twin code) and the order of everything else. Task details of other waves stay in their own plans.

**Goal:** finish the whole system the user asked for: the five open failures fixed, a self-made light AI model for lanes, lines and objects, an Autoware-style RViz command center, and the user's digital twin (CAN-FD + AI detector + safety shield) connected correctly. Close with one validated CARLA run and a Thai report.

**Architecture:**
- **One per-tick stack.** `adas/` stays a pure per-tick stack with frozen dataclasses. Every new path sits behind an opt-in flag, so the flags-off baseline stays bit-identical (51/51).
- **Model detections.** The self-made segmentation model (plan 2026-12-04, M1–M4) is the AI detector. Its objects come out as the user's `PerceivedObj3D`, so the user's `tracker_step`, `shadow_compare` and twin panels consume them unchanged.
- **YOLO.** `AIDetector` (YOLO/ONNX) stays as an optional second backend, not a second pipeline.
- **The twin stays shadow-only.** It reports to RViz and never writes the actuator command.

**Tech Stack:** Python 3.12, numpy, scipy, torch 2.14.1+cu126 (PC B training venv only), onnxruntime 1.32 CPU, CARLA 1.0, ROS 2 Jazzy, RViz 2, Pillow.

**Spec:** the user's requests up to 2026-12-04:
- the full command center, plus fixing the five open failures
- a self-made light AI model for lines, lanes and objects
- "อยากให้จัดระเบียบ code ใหม่ clean and refactor for optimize performance": reorganise the code, clean it, and refactor it for performance
- "plan all and record to md"

Earlier plans still bind; their task text is not repeated here:
- `2026-12-03-command-center.md`, which also holds the ledger
- `2026-12-03-open-failures-and-command-center.md` (Tasks A–G)
- `2026-12-04-ai-perception-and-autoware-view.md` (M1–M7, V1–V4, SDLC Part 0)

## Global Constraints

- Signs: e_y > 0 is right of path, delta > 0 steers right. SI units throughout.
- New behaviour is opt-in through a `StackConfig` flag or a CLI flag, default off. Flags off must give bit-identity 51/51 (`ident.py` + `cmp_ident.py`) and a green full suite.
- RNG draw order is a contract: no new draws on the flags-off path.
- `.sh` files and `adas/ros/*.py` use LF. `adas/road/path.py` stays CRLF. Every other new file uses LF.
- New code goes in `adas/`, untracked. Do not modify `src/`, and do not reuse the old code.
- Do not touch `E:\04_Simulation\SAC_Prius_AD`, `~/sacprius*`, other users' CARLA (port 3000), or other work's `~/carla*` logs.
- Outputs go to `B:\06_Media\ADAS_CommandCenter`. No old project code goes on drive B.
- No commit, branch or push without the user's explicit word.
- Constants that are not from a standard are marked `# PROPOSED`.

## Review Focus

1. **Shadow metrics in mixed frames.** When the AI and the truth are in different frames (world x/y against path s/l), recall must not silently read 0 %. A test pins the same-frame match.
2. **AI off.** When no AI runs, the panel must say "NO DATA", not "0 % recall" in red.
3. **One dropped CAN frame.** One dropped frame must not latch MRM forever. Health recovers after N good frames, while the fault code (DTC) stays visible for diagnostics.
4. **Twin cost.** The twin must not slow the 20 Hz loop. The AI runs at most once per tick, and any model loads once per run.
5. **Flags off.** With every flag off, the twin, the model and the shield must not touch the stack, the RNG or the CSV columns.

## Status board

| Item | State | Next action |
|---|---|---|
| Task 1 (lap fix, tolerance 4.0 m) | complete | none |
| Task 2 + 3b (light camera wiring) | DONE_WITH_CONCERNS, unreviewed | review (Wave R) |
| Task 3a, 4, 5 | fix round 1 done, re-review pending | re-review (Wave R), then V1 fixes |
| Task A (M9 +0.5 m station fault) | stopped by the user, unreviewed | re-dispatch (Wave 2) |
| Task B (`j_kappa_cap` 2.5) | DONE_WITH_CONCERNS, offline 57/58 | review, then wire in M6 |
| Task D (`vru_caution`) | DONE_WITH_CONCERNS, offline 2 → 0 impacts | review, then wire in M6 |
| Task E (HMI sound) | DONE_WITH_CONCERNS, nobody heard it | review, then live listen in V4 |
| camset_1 dataset | stopped at route 5 (T10 s5) | finish in M1 recording |
| User twin code (`ai_detector`, `tracker`, `canbus`, `shield`, `twin_hook`, `twin_panels`) | refactored on 2026-12-04: detector built once, LiDAR projected once per frame, CRC table, `_probe.py` moved out; 43/43 tests pass | Wave T |
| Plan 2026-12-04 (M1–M7, V1–V4) | 2026-12-04 user: YOLO26 only; own model (M1 rec, M2, M3, M4-seg) cancelled | V2, A, M5, M6, M7/V4 |

## Wave R: reviews of work already done (parallel, read-only)

- [ ] **R1.** Review Task 2 + 3b (`review-23b.md`).
- [ ] **R2.** Re-review the round-1 fixes of 3a, 4 and 5.
- [ ] **R3.** Review Tasks B, D and E against their reports.
- [ ] **R4.** Review the user's twin code after the 2026-12-04 refactor (`ai_detector`, `tracker`, `canbus/*`, `shield`, `twin_hook`, `twin_panels`).

Reviewer: a Sonnet subagent per row. Findings go to the ledger. Important findings become fix rounds before Wave 3.

## Wave T: digital twin correctness (the user's code)

### Task T1: shadow comparison in one frame

**Files:** modify `adas/sim/twin_hook.py` and `adas/tests/test_twin_integration.py`.

**Interfaces:**
- `twin_carla_tick(state, cfg, obs, out, dt, ai_objs=(), ai_latency_ms=0.0, active_backend="", to_path: Callable[[float, float], tuple[float, float]] | None = None, lead_gap: float = math.nan, lead_rel_v: float = 0.0)`
- `to_path(x, y) -> (s, l)` wraps `path.project(x, y, 0.0, s_hint).s` / `.e_y`. It is built in `run_carla.py`.

**Rules:**
- Truth is the actor centre: `(a.s_rear + 0.5 * a.length, a.l)`.
- AI tracks are mapped through `to_path` before `shadow_compare`.
- If `to_path` is None and AI tracks exist, the shadow block is `None`. Never compare across frames.

**Tests:**
- `test_shadow_same_frame_matches`: an actor at s_rear 48, length 4, l 0, and an AI object whose `to_path` gives (50.3, 0.1) produce tp 1, fp 0 and fn 0.
- `test_shadow_none_without_path_map`

### Task T2: AI off shows NO DATA, AI on really runs

**Files:** modify `adas/sim/twin_hook.py`, `adas/carla_bridge/run_carla.py`, `adas/ros/twin_panels.py`, `adas/tests/test_twin_panels.py` and `adas/tests/test_twin_integration.py`.

**Rules:**
- When `cfg.ai_model == ""` and no model runs, the payload `ai_perception` is `{"backend": "off"}` with no shadow. The panel then draws "NO DATA" (muted) in the AI box and the shadow footer.
- When an AI source is set, `run_carla` calls it once per tick on the frame the lane eye already grabbed, never a second camera read. The source is `--ai-model` (YOLO/ONNX through `detect_frame`, using the cached `_default_detector`), or `--seg-model` after M4 (through `objects_from_seg`, converted to `PerceivedObj3D`). The latency comes from `detect_frame`.

**Tests:**
- `test_ai_off_payload_has_no_shadow`
- `test_panel_ai_off_draws_no_data`, which checks that no red 0 % appears

### Task T3: CAN health recovers, DTC stays latched

**Files:** modify `adas/canbus/bus.py` and `adas/tests/test_canbus.py`.

**Interfaces:**
- `CanFaultConfig.recover_after: int = 10` (`# PROPOSED`)
- `CanBusState.good_streak: int = 0`

**Rules:**
- Every OK frame increments `good_streak`, and every error resets it to 0.
- `healthy = good_streak >= recover_after or dtc_mask == DTC_NONE`.
- `dtc_mask` clears only through `clear_dtc`.

**Tests:**
- `test_single_drop_recovers_after_10_good_frames`: healthy is False on the drop and on frames 1–9 after it, True on frame 10, and `dtc_mask & DTC_DROPPED` stays set.
- The existing `test_stale_recovery_clear_dtc_and_non_monotonic_guard` is updated to the new rule.

### Task T4: RSS input from CARLA

**Files:** modify `adas/carla_bridge/run_carla.py`, passing the gap into `twin_carla_tick`.

**Rules:**
- `lead_gap = truth_gap(obs.actors, obs.s_front, obs.s_back, obs.ego_l, p)`, already computed for the log, so reuse that value. `inf` maps to `nan`.
- `lead_rel_v` is the lead actor's `v` minus `obs.v`.
- `lead_is_vru` is set when the actor kind is a pedestrian or a cyclist.

**Test:** `test_twin_tick_rss_fires_on_close_lead`, a fake obs with a gap of 5 m at 15 m/s, gives the shield reason `RSS_STOP_MARGIN`.

### Task T5: housekeeping

- [ ] Convert `adas/viz/live_link.py` and `adas/tests/test_vru_caution.py` to LF. Both are CRLF now and were LF in snapshot t1. Check with `crs.py`.
- [ ] Add `test_default_detector_built_once`: two `detect_frame` calls without `detector=` and with the same config return the same `_default_detector(cfg)` object.
- [ ] Add `test_lidar_once_matches_per_box`: `detect_frame` positions equal `project_box_to_ground(..., lidar_pts)` per box.
- [ ] Ask the user whether `scratchpad/moved/_probe.py` can be deleted.

## Waves 1–3: plan 2026-12-04 (unchanged, with one interface change)

Run M1, M2 and V1 in Wave 1, then M3, M4, V2 and Task A (re-dispatched) in Wave 2, then M5, M6 and M7/V4 in Wave 3, exactly as written in `2026-12-04-ai-perception-and-autoware-view.md`.

- **Change to M4.** Besides `SegObject`, M4 provides `to_perceived(objs: tuple[SegObject, ...], cam_to_world: np.ndarray) -> tuple[PerceivedObj3D, ...]` (source `"seg"`). This lets T2, the tracker and the shadow panel use the model with no second object type. Add the test `test_to_perceived_keeps_class_and_xy`.
- **Change to M6.** M6 also wires `--twin --ai-model` / `--seg-model` per T2, and the T4 lead inputs.

## Wave V5: carlaviz-style LiDAR HUD with real AI perception (user request 2026-12-04, with a reference image)

Ruling: the view is restyled inside RViz 2, because that is what the user runs. We do not build a web viewer, since that would be a second app to maintain. The cost of this choice is that there is no mouse-hover tooltip, so labels are drawn instead.

### Task V5: restyle the live view to the reference

**Files:**
- modify `adas/ros/live_node.py` (`_road`, `_scene`, `_ai_objects`, `_actor`, `_signal`, `_lidar`, `_panels`), `adas/ros/adas.rviz` and `adas/viz/live_link.py` (only if a header key is needed)
- create `adas/ros/hud_gauges.py` (Pillow only, like `panels.py`)
- tests in `adas/tests/test_hud_gauges.py` and `adas/tests/test_live_link.py`

**Look (from the reference image):**
- **Background:** RViz near-black (30, 30, 30). Grid off.
- **LiDAR:**
  - Coloured by height with a rainbow (cyan near the ground, then green, yellow and red as points get higher), point size 0.06 m, no decay.
  - When the seg model runs (M3/M4), a second LiDAR display colours points by the model's class (vehicle orange, person magenta, road dim). It is off by default.
- **Road:** lane and road edges are thin white lines; crosswalks and stop lines are white.
- **Path:** the planned path is a solid green band (0, 230, 64) at alpha 0.85, 2.0 m wide, from the ego along the plan horizon. It is red past a stop line (V2 rule).
- **Ego:** a grey box or mesh with the text "v, delta, a" above it, for example `4.67, 0.02, 0.10`.
- **Objects come from the AI.**
  - Tracks come from the twin payload `ai_objects`: `tracker_step` over `PerceivedObj3D` from the seg model (M4 `to_perceived`) or from `--ai-model`.
  - Each track is an orange (255, 140, 0) box at alpha 0.85, with a label `<cls> <id>` above it.
  - Simulator truth is a separate display "/truth (sim)" drawn as a thin grey outline, off by default.
  - With no AI, a text "AI PERCEPTION: NO DATA" is drawn near the ego. The view never falls back to truth silently.
- **Traffic:**
  - Stop signs are a red octagon outline with the text STOP painted on the road.
  - Traffic lights are a small lamp coloured by the AI or camera light state.
- **Right column:** two dial gauges, "Acceleration m/s^2" and "Speed m/s". They are drawn by `hud_gauges.draw_gauge(title, value, unit, lo, hi)` as a 220×180 image: arc, needle, value in big digits.
- **Left column:** the camera image, a "Game" table (sim time s, frame) and the existing cards.
- **RViz Displays** are grouped and named like the reference: `/drawing`, `/traffic` (traffic lights, stop signs), `/vehicle`, `/object/vehicles`, `/lidar`, `/truth (sim)`, so that ticking them on and off works like the layer list in the image.

**Tests:**
- `test_gauge_needle_at_mid_value`: the needle pixel sits on the arc at 50 % for value = (lo + hi) / 2
- `test_gauge_nan_draws_dash`
- `test_ai_objects_drawn_orange_truth_hidden`: the marker array from `_ai_objects` has colour (1.0, 0.55, 0.0) and no truth markers unless the truth flag is on
- `live_node.py --self-check` on ROS_DOMAIN_ID 43

**Done:** a screenshot of a live Town10 drive on PC A that matches the reference layout, saved to `B:/06_Media/ADAS_CommandCenter/live_20261204/hud_v5.png`.

## Execution order

| Wave | Tasks | Agents | Blocks on |
|---|---|---|---|
| R | R1–R4 reviews | 4 Sonnet reviewers in parallel | none |
| T | T1, T3, T5 in parallel; then T2 and T4 (both touch `run_carla.py`), one agent | 3 Sonnet, then 1 | R4 findings folded in |
| 1 | M1, M2, V1 (+ `ran_red` and flood-fill fixes) | 3 Sonnet in parallel | Wave R fix rounds for 3a/4/5 |
| 1b | Record the dataset (finish camset_1), train on PC B | controller | M1, M2 |
| 2 | M3, M4 (+ `to_perceived`), V2 + V5 (one view agent), Task A | 4 Sonnet | M2 ONNX file for integration |
| 3 | M5 docs, M6 wiring (B, D, model, twin), then M7/V4 CARLA validation | 1 Sonnet + controller | Waves T, 1, 2 reviewed |
| Gate | Full suite green, bit-identity 51/51, pyflakes clean, line endings checked | controller | Wave 3 |
| End | Final whole-branch review (most capable model), Thai report with numbers and screenshots in `B:/06_Media/ADAS_CommandCenter/live_20261204/`. No commit without the user's word. | | |

## Done means

**Open failures:**

| Failure | Done when |
|---|---|
| M9 +0.5 m station fault | 30/30 |
| Jerk matrix | passes on new seeds |
| `vru_cyc_40` and `vru_cyc_60` | no impact |
| HMI sound | heard live |
| Camera lane keeping | true |e_y| max ≤ 0.70 m |

**Model**, on the hold-out routes:
- lane availability ≥ 90 %
- e_y rms ≤ 0.20 m
- IoU: road 0.90, marking 0.60, vehicle 0.70, pedestrian 0.50, light 0.50
- ≤ 1.0 M parameters, ≤ 4 MB, CPU latency ≤ 15 ms p50 and ≤ 25 ms p95

**Twin:**
- shadow recall is measured in one frame
- one dropped CAN frame recovers in 10 frames
- RSS fires on a close lead
- the twin adds ≤ 2 ms per tick (AI time not counted)

**Command center:** the Autoware layout, seen live, with every audit row closed.

**Risks:**
- The CARLA 1.0 segmentation tag ids are not yet verified live (M1 checks them first).
- The torch download is 2.5 GB.
- Training takes about 1–2 h (estimate).
- Twin T2 adds AI latency to the loop; at 20 Hz the budget is 50 ms per tick.
- The model is trained on CARLA only (sim-to-real gap, recorded in the model card).
