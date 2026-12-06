# AI Perception Model + Autoware-Style Command Center Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (Sonnet implementers, one review per task). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** replace the hand-tuned lane and light detection with one small model we train ourselves, which also finds cars, people, bikes, lights and signs. In the same piece of work, rebuild the RViz command center to look and read like the Autoware reference the user sent.

**Architecture:**
- **Model.** One multi-task segmentation network, about 0.5 M parameters, built from depthwise-separable blocks. The input is a 512×256 crop of the front camera.
- **Training data.** Labels come from the CARLA 1.0 semantic-segmentation camera. Training runs on PC B (RTX 3080 Ti) with torch. The model is exported to ONNX, and the stack runs it with onnxruntime.
- **Lane fit.** The model's marking mask replaces only `marking_points()`. The existing robust cubic fit in `lane_cam.py` stays.
- **Objects and lights.** Objects come from connected components of the mask plus a flat-ground distance. Light colour is read inside the model's light pixels by the existing `classify_light`.
- **Opt-in.** Every new path is behind a flag that is off by default, so the flags-off baseline stays bit-identical.

**Tech Stack:** Python 3.12, numpy, torch 2.14.1+cu126 (PC B training venv only), onnx, onnxruntime 1.32 (CPU, both PCs), CARLA 1.0, ROS 2 Jazzy, RViz 2, Pillow.

**Spec:** the user's requests of 2026-12-03:
- "จับเส้น จับเลน อยากให้มาจาก model ai ที่ทำเอง จับส่วนอื่นๆด้วย เน้น เบา optimize": lines and lanes detected by a self-made AI model, plus other objects; light and optimized.
- "call all skill impeccable hallmark design ที่ใช้ประโยชน์ได้จริง": call the impeccable, hallmark and other design skills that are actually useful.
- The Autoware RViz + CARLA reference screenshot.
- "sdlc add on": an SDLC add-on.

Earlier plans still bind:
- `2026-12-03-open-failures-and-command-center.md` (Tasks A–G)
- `2026-12-03-command-center.md`

## Global Constraints

**Repository and process**
- `.superpowers/sdd/2026-12-03-command-center/rules.md` and `parallel.md` apply:
  - No git writes. Nothing is committed and no branch is created until the user says so.
  - New code goes only under `adas/`. Do not modify `src/` or `dsunet_training/`, and do not import from either ("ไม่ต้องใช้โค้ดเก่า", do not use the old code).
  - Each implementer edits only the files in its own list.
- New behaviour is opt-in. With all new flags off, `ident.py`/`cmp_ident.py` against `ident_t0.pkl` must show 51/51 identical, and RNG draw order is unchanged.
- Signs: e_y > 0 means right, delta > 0 means right. SI units.
- Line endings:
  - `.sh` and `adas/ros/*.py` are LF. New files are LF.
  - `adas/road/path.py` stays CRLF.

**Dependencies**
- torch exists only in a separate training venv on PC B: `~/fvpc_train_venv`.
- The runtime adds exactly one dependency, `onnxruntime`. If it is missing, the model path reports "model unavailable" and the stack keeps running on the classical detector. Never crash.

**PC B**
- Write only to `~/fvpc_adas`, `~/fvpc_adas_venv`, `~/fvpc_train_venv` and `/tmp/fvpc_*`. No sudo, no apt.
- Do not touch `~/sacprius*`, other users' CARLA, or port 3000.
- Start CARLA only when port 2000 is free. Train only when CARLA is not running (it needs 8.5 GB of the 12 GB GPU).
- The disk has 113 GB free. The dataset budget is ≤ 15 GB, as PNG/NPZ.

**Measurement**
- Acceptance numbers are never relaxed. A miss is reported with its numbers.
- The hold-out routes T03 s10, T04 s60, T05 s20 and T10 s20 are never used for training, tuning or threshold picking.

**Budgets**

| Item | Limit |
|---|---|
| Parameters | ≤ 1.0 M (target 0.5 M) |
| ONNX file | ≤ 4 MB |
| Model + post-processing, median | ≤ 15 ms on PC B CPU (20 cores) |
| Model + post-processing, p95 | ≤ 25 ms on PC B CPU |
| Total camera time | must not exceed today's 20 ms median classical detector |

**Accuracy gates** (on hold-out, against truth from `run.npz`)
- Camera lane availability ≥ 90 %.
- e_y error rms ≤ 0.20 m; e_y error max ≤ 0.70 m on ticks where a lane is reported.
- Mask IoU, from the segmentation labels:
  - road ≥ 0.90, lane marking ≥ 0.60, vehicle ≥ 0.70
  - pedestrian ≥ 0.50, traffic light ≥ 0.50
- A confidently wrong lane must become "no lane".

**Screen**
- On-screen text is English (WSL has no Thai font).
- Colour always comes with a word or a shape.
- Stale data must look different from live data (ISA-101).

**Simulator truth**
- Simulator truth (light state, segmentation labels) is labelled `[SIM]` wherever it is shown or logged.

## Review Focus

1. **Night, rain or sun glare on held-out weather.** The model must give "no lane" or low confidence, never a confident wrong lane. Test: `test_seg_lane.py::test_low_confidence_mask_gives_no_lane`.
2. **onnxruntime missing or the model file corrupt.** The stack falls back to classical with one warning. Test: `test_seg_runtime.py::test_missing_model_falls_back`.
3. **Image size different from the training crop** (another camera resolution). Resize and crop by config, or raise a clear error at start, never mid-run. Test: `test_seg_runtime.py::test_wrong_size_raises_at_load`.
4. **Viewer link lost.** After about 1 s the HUD shows "NO SIGNAL n s", not the last green state. Test: `test_panels.py::test_stale_hud`.
5. **A malformed header field.** One bad field must not blank the whole frame. Test: `test_panels.py::test_bad_field_draws_dash`.

---

## Part 0: SDLC add-on (applies to every task below)

| Phase | Artifact | Where |
|---|---|---|
| Requirements | REQ-PER-01..06 and REQ-HMI-10..16, one line each, with acceptance numbers from Global Constraints | `adas/REQUIREMENTS_TRACE.md`, new section "AI perception and command center" |
| Hazard | New hazards: model false lane (HZ-PER-1), missed VRU (HZ-PER-2), stale HMI (HZ-HMI-3). Each gets its mitigation and the test that shows it. | `docs/project_design/HARA_DRAFT.md` |
| Design | This plan, plus the design audit (Part 1), plus the model card (Task M5) | `docs/project_design/AI_PERCEPTION_DESIGN.md` (new) |
| Implementation | TDD per task: RED evidence, then GREEN evidence, in the task report | `.superpowers/sdd/2026-12-03-command-center/task-*-report.md` |
| Verification | Unit tests, full suite, pyflakes, line endings, bit-identity | controller, after each wave |
| Validation | Hold-out CARLA routes, plus a live Town10 drive with RViz and a screenshot | Task M7 / V4 |
| Config management | Dataset manifest (seed, map, weather, frame count, sha256), model sha256 and training command, recorded in the model card | `adas/perception/models/MODEL_CARD.md` |
| Release gate | Every REQ row has a test id and a measured number, or is marked FAIL with its number. The user approves any commit. | final report |

`test_safety_docs.py` checks these documents. Read it before editing them.

## Part 1: Design audit (hallmark audit + impeccable critique + uxui-law)

**What was compared:**
- the live screenshot `B:/06_Media/ADAS_CommandCenter/live_20261203/rviz_v2_first_live.png`
- the Autoware reference
- `adas/ros/panels.py` and `adas/ros/live_node.py`

**Mode:** impeccable Operate. Restraint, one font, colour reserved for abnormal states.

| # | Severity | Tell | Where | Fix |
|---|---|---|---|---|
| 1 | Critical | No stale-data indication. After link loss the screen keeps showing "ADAS ON" in green. | `live_node.py` pump | Wall-clock watchdog. After 1.0 s: HUD grey, banner "NO SIGNAL 3.2 s", trends frozen with a hatched band. |
| 2 | Critical | One malformed field skips the whole frame, including lidar and camera. | `draw_hud`/`draw_rules` | Try each field separately, draw "-" on error, count the errors in the events panel. |
| 3 | High | "Stopped" and "Collision warning" are graded red VIOLATION. | `_RED_WORDS` | Stopped = INFO. Collision warning = WARN. Red only for an actual violation or MRM. |
| 4 | High | The rainbow lidar dominates the 3D view, so the plan band is lost. | `adas.rviz` PointCloud2 | Flat grey intensity, size 0.03, alpha 0.35. Ego-lane objects coloured only by the model class. |
| 5 | High | No Autoware-style driving overlay. Steering, speed and limit are only in the text HUD. | 3D view | Overlay text/markers at the ego, as in the reference (Task V2). |
| 6 | Medium | Light beige margins around the image panels. | `make_layout.py`, dock style | Dock background set to BG (16,18,22), no frame. |
| 7 | Medium | Tiny telemetry text at the top left of the camera overlay. | camera overlay | Remove it; it duplicates the HUD. |
| 8 | Medium | Road curvature shows 0.00. | `format_value` | Curvature shown as radius in m ("R 240 m"); "straight" above 2000 m. |
| 9 | Medium | The limit circle shows "-". | HUD | Show "LIMIT —" plus the reason ("no sign seen"). |
| 10 | Low | The state is shown twice in the HUD; unknown keys are shown raw; the table draw takes 19.6 ms inside pump. | HUD, table | Draw the state once. Add labels for unknown keys or hide them. Redraw the table at 2 Hz. |

Count: 2 critical, 3 high, 4 medium, 1 low.

**Target layout.** It follows the Autoware reference while keeping our docks; see `make_layout.py`.

- **Centre: 3D view.**
  - Black background (8,9,11). Lanelet lines thin white/grey (180,184,190 at 0.6 alpha).
  - Drivable area a dark grey-green polygon (34,44,38). Range rings every 10 m, labelled 10/20/30.
  - Plan band green (76,195,138, alpha 0.5), with its last metres red where it ends at a stop wall. The stop wall itself is a red vertical plane labelled "STOP: RED LIGHT".
  - Ego lane boundaries in blue (108,149,255).
  - Model objects as boxes: vehicle in white outline, VRU in amber, with the class word above each box.
- **Overlay on the 3D view, top-left** (an RViz Overlay text marker, or a `jsk_rviz_plugins`-free TextViewFacing marker at the ego):
  - steering wheel glyph plus "0.0 deg" in cyan (90,200,230)
  - speed "0.00 km/h" big, with "limit 72 km/h" under it
  - turn arrows, dashed, lit amber when a turn signal is active
- **Left column:** camera with model overlay (mask tint plus lane fit), rules, events.
- **Right column:** state panel as in Autoware:
  - STOPPED in orange, FailSafe NONE in green, ADAS mode
  - then trends, then the parameter table

---

## Wave 1: can run in parallel (disjoint files)

### Task M1: labelled recording in CARLA (RGB + semantic segmentation)

**Files:**
- Create: `adas/carla_bridge/seg_record.py`, `adas/tests/test_seg_record.py`
- Modify: `adas/carla_bridge/sensors.py`. Add an optional segmentation camera to `SensorRig(seg=False)`, at the same pose and FOV as the RGB camera and matched by frame through `FrameBuffer`.

**Interfaces:**
- Produces: `python -m adas.carla_bridge.seg_record --map M --spawn-index N --seconds S --weather W --every K --out DIR`
  - writes `DIR/{frame:06d}_rgb.png`, `DIR/{frame:06d}_seg.png` (R channel = CARLA tag) and `DIR/meta.jsonl`
  - each `meta.jsonl` line holds frame, t, e_y_true, e_psi_true, kappa_true, map, weather, seed
- Produces: `TAGS` dict in `seg_record.py`, mapping a CARLA tag to our class id:

  | Our class | id | CARLA tags |
  |---|---|---|
  | background | 0 | everything else |
  | road | 1 | 1 |
  | marking | 2 | 24 |
  | vehicle | 3 | 14, 15, 16 |
  | pedestrian | 4 | 12 |
  | cyclist | 5 | 13, 18, 19 |
  | traffic light | 6 | 7 |
  | sign | 7 | 8 |

  `TAGS` is verified live first: spawn one segmentation camera, print the unique tags of 10 frames on Town10HD_Opt, and record the output in the report.

- [ ] Write `test_tag_map_covers_every_class` and `test_seg_png_roundtrip` (synthetic BGRA → class mask), and watch them fail.
- [ ] Implement. The segmentation camera is created only when `seg=True`; with seg off, `SensorRig` is unchanged.
- [ ] Live check on PC B (controller runs it): 10 frames, then print the tags present.
- [ ] Record the dataset with the controller. CARLA is not running anything else.

  | Set | Routes | Weathers |
  |---|---|---|
  | Train | T03 s46, T04 s23, T04 s4, T05 s1, T10 s5, plus T01, T02, T06, T07 at 2 spawn indices each | ClearNoon, WetCloudyNoon, HardRainNoon, ClearSunset, ClearNight |
  | Validation | T03 s46 at a new seed | as above |
  | Hold-out | T03 s10, T04 s60, T05 s20, T10 s20 | all 5 weathers, recorded but locked |

  Every 5th tick, 45 s per route, NPC 30. Target is about 25 k train frames and at most 12 GB.
- [ ] Write the dataset manifest (sha256 of each file list) to `B:/06_Media/ADAS_CommandCenter/seg_dataset/manifest.json`.

### Task M2: model and training script (PC B, torch)

**Files:**
- Create: `adas/perception/seg_net.py` (torch, imported only by the training script), `adas/perception/train_seg.py`, `adas/tests/test_seg_net.py` (skipped when torch is absent)

**Interfaces:**
- Produces: `SegNet(n_classes=8, width=16)`.
  - Encoder: stem conv 3→16 s2, then DS blocks 16→24 s2, 24→32 s2, 32→64 s2, 64→96 s2 (×2), and a light ASPP (dilations 1, 2, 4) at 1/32.
  - Decoder: FPN-style with skips at 1/8 and 1/4, upsampled to 1/2.
  - Heads: seg logits (8 classes) plus one lane-marking edge head at 1/2 for thin lines.
  - Original code; `dsunet_training/` is not used.
- Produces: `train_seg.py --data DIR --out DIR --epochs 40 --bs 32 --lr 3e-3`.
  - AdamW with cosine schedule and AMP.
  - Loss: CE with class weights (marking ×4, light ×4, VRU ×3) plus Dice on marking.
  - Augment: brightness, contrast, hue, blur, ±3 % scale. No horizontal flip: e_y sign matters for the lane fit.
  - Writes `best.pt`, `metrics.json` and `model.onnx` (opset 17, input 1×3×256×512 float32 0..1, output 1×8×128×256).
- [ ] Write the tests: `test_param_count_below_1m`, `test_output_shape`, `test_onnx_export_matches_torch` (max abs diff < 1e-4). Watch them fail.
- [ ] Implement.
- [ ] Controller on PC B: create `~/fvpc_train_venv` and install torch 2.14.1+cu126, onnx and onnxruntime. Train with CARLA stopped and log to `/tmp/fvpc_train.log`.
- [ ] Report validation IoU per class and the epoch-time curve. Hold-out stays untouched.

### Task V1: command-center fixes (audit rows 1–4, 6–10)

**Files:** `adas/ros/panels.py`, `adas/ros/live_node.py`, `adas/ros/adas.rviz`, `adas/tests/test_panels.py`, `.superpowers/.../make_layout.py`

**Agent:** resume the Task 5 agent `a3d2da5a5b1784d6a` with this list plus review-5's findings.

**Tests:**
- `test_stale_hud`: no message for 1.2 s produces the text "NO SIGNAL" and a grey state.
- `test_bad_field_draws_dash`: `rules={"ldw": object()}` still draws the rest, and the frame is published.
- `test_stopped_is_info`.
- `test_curvature_as_radius`: kappa 0.004 shows "R 250 m"; kappa 1e-4 shows "straight".
- `test_table_redraw_rate`: the table is drawn at most 2 times per second.

Also:
- The `ran_red` latch fix in `adas/viz/live_link.py` goes to agent `ad6a149280d17c4b5`: accept `np.True_`/1.0, treat a NaN/None t as no hold, and reset when t goes back.
- The `light_cam` flood-fill cap (box at most 120×120 px after downscale) goes to agent `ae1e9ae6e880e5056`.

## Wave 2: after M1 + M2

### Task M3: runtime and lane from the model

**Files:**
- Create: `adas/perception/seg_runtime.py`, `adas/perception/seg_lane.py`, `adas/tests/test_seg_runtime.py`, `adas/tests/test_seg_lane.py`
- Modify: `adas/carla_bridge/lane_eye.py`, adding `source: "classic" | "model"` (default "classic")

**Interfaces:**
- `SegModel.load(path: str) -> SegModel | None`. It returns None, with one warning, when onnxruntime is missing or the file is bad. It uses `intra_op_num_threads=4`.
- `SegModel.run(rgb: np.ndarray) -> SegOut`. The input is 720×1280×3 uint8. The crop is rows 300..556 of the half-width 640 image, set in `SegConfig(crop_top=300, size=(512, 256))`. `SegOut` holds `classes: uint8 HxW`, `conf: float16 HxW`, `ms: float`.
- `marking_points_from_seg(out: SegOut, cfg: LaneCamConfig) -> tuple[np.ndarray, np.ndarray]` maps marking pixels with conf ≥ 0.6 through the same IPM as `marking_points`. `detect_lane` then gets them through a new optional argument `points=`.

**Rules:**
- If fewer than 30 marking points pass, or the fit residual is above `cfg.max_resid`, return None, meaning "no lane".

**Tests:**
- `test_missing_model_falls_back`
- `test_wrong_size_raises_at_load`
- `test_low_confidence_mask_gives_no_lane`
- `test_points_match_classic_ipm`, on a synthetic mask with known line positions; tolerance 0.05 m

### Task M4: objects and lights from the model

**Files:** create `adas/perception/seg_objects.py` and `adas/tests/test_seg_objects.py`

**Interfaces:**
- `objects_from_seg(out: SegOut, cam: CamGeom) -> tuple[SegObject, ...]`
  - `SegObject(cls, u0, v0, u1, v1, x_m, y_m, conf)` is a frozen dataclass.
  - Uses connected components per class, implemented with `scipy.ndimage.label`, which is already installed.
  - Distance comes from the bottom row hitting flat ground at `cam_z`.
- `light_from_seg(out, rgb) -> tuple[LightColor, float]` runs `classify_light` on the biggest light component above the horizon.

**Use:**
- Shadow only: the CSV columns are `seg_n_veh`, `seg_n_vru`, `seg_light`, `seg_ms`, and RViz shows the boxes.
- Objects never enter `WorldObs` in this plan. Feeding them to AEB is a separate decision for the user.

**Tests:**
- `test_two_blobs_two_objects`
- `test_ground_distance_at_10m`: a synthetic box whose bottom row maps to 10 m gives x within ±0.5 m
- `test_tiny_blob_ignored`: fewer than 20 px is ignored

### Task V2: Autoware-style 3D view and overlay

**Files:** `adas/ros/live_node.py` (`_road`, `_scene`, `_signal`, new `_overlay`, `_seg_boxes`), `adas/ros/adas.rviz`, `adas/viz/live_link.py` (new header keys `seg` and `steer_deg`), `adas/tests/test_live_link.py`, `adas/tests/test_panels.py`

The colours and items are those listed under "Target layout" in Part 1.

**Tests:**
- `test_plan_band_red_tail_at_stop`: the stop line is 20 m ahead, so the last points ≥ 17 m are red
- `test_overlay_texts`: "deg", "km/h" and "limit" are present
- `live_node.py --self-check` on ROS_DOMAIN_ID 43

## Wave 3: integration and validation

### Task M5: model card and docs

**Files:**
- `adas/perception/models/MODEL_CARD.md`: data, classes, sizes, IoU per class on validation and hold-out, latency p50/p95, known failures, sha256
- `docs/project_design/AI_PERCEPTION_DESIGN.md`
- `REQUIREMENTS_TRACE.md`, `HARA_DRAFT.md` rows (Part 0)

### Task M6: wiring flags

**Files:** `adas/carla_bridge/run_carla.py`, `adas/carla_bridge/campaign.py`, `adas/sim/pipeline.py`

**Flags:**
- `--lane-source model`
- `--seg-model PATH`
- `--seg-shadow`, which writes the M4 columns
- the pending ones from the earlier plan:
  - `--j-kappa-cap 2.5` (Task B)
  - `--vru-caution` (Task D: `StackConfig.vru_caution`, `StackMemory.caution_mem`, `caution_speed` call, `v_target` min and `a_ff` per `task-D-report.md`)

**Checks:**
- Flags off: bit-identity 51/51 and full suite green.

### Task M7 / V4: CARLA validation on PC B, viewer on PC A

1. **Hold-out lane routes.** Run the 4 hold-out routes × 5 weathers twice, `--camera shadow --lane-source classic` and then `model`. Report availability, e_y rms and e_y max per route, plus the latency p50/p95. The gates are those in Global Constraints.
2. **Control.** If the shadow gates pass, run `--camera control --lane-source model` on the 4 hold-out routes. Report the true |e_y| max against the 0.70 m limit.
3. **Command center.** Live Town10 drive with all flags on, `--lights` and the new RViz with sound. Take a screenshot to `B:/06_Media/ADAS_CommandCenter/live_20261204/`.
4. **Earlier failures.** Re-test the open failures:
   - jerk matrix on other seeds
   - `vru_cyc_40`/`vru_cyc_60`
   - M9: re-dispatch Task A; the user stopped its last run
   - the s = 712 m spot

## Execution order and agents

| Wave | Tasks | Agents (Sonnet) | Blocks on |
|---|---|---|---|
| 0 | Ledger: log review-5, Task 2/3b, B, D; A stopped by the user | controller | none |
| 1 | M1, M2, V1 (+ the `ran_red` and flood-fill fixes) | 3 to 5 in parallel | none |
| 1b | Record the dataset, then train | controller on PC B | M1, M2 |
| 2 | M3, M4, V2, Task A (re-dispatched) | 4 in parallel | M2 ONNX file for M3/M4 integration (synthetic masks before that) |
| 3 | M5, M6, then M7/V4 | 1 + controller | waves 1–2 reviewed |
| End | Final whole-branch review (most capable model), Thai report to the user. No commit without the user's word. | | |

**Risks:**
- The segmentation tag ids differ in 1.0. M1 checks them live first.
- The torch download is 2.5 GB on PC B.
- Training time is about 1–2 h for 40 epochs at 25 k frames (estimate).
- Sim-to-real: the model is trained on CARLA only, which goes in the model card as a limit.
