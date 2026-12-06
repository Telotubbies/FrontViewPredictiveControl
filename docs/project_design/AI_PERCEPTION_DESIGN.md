# AI perception design (pretrained models, no training)

Status: draft of 4 Dec 2026. Numbers come only from report files in
`.superpowers/sdd/2026-12-03-command-center/`. A measurement that was not done is written PENDING(<report file>).

## 1. Rule: no training of any kind

User decision of 4 Dec 2026, in the roadmap (`docs/superpowers/plans/2026-12-04-fsd-math-ai-roadmap.md`):
any pretrained model may be used, chosen for performance and low latency. There is no training, no
fine-tuning, no imitation learning, no reinforcement learning, no end-to-end network and no learned head.
Weights are used as shipped. Format conversion (ONNX, TensorRT) is allowed because it is not training.
The earlier own-model work was cancelled and its files were moved out of the repository tree
(`progress.md`).

## 2. Model per slot

| Slot | Model in use | Alternative measured | Why this one | Licence |
|---|---|---|---|---|
| detect | yolo26n, TensorRT FP32 engine | yolo26n PyTorch | lowest latency of all candidates (2.08 ms p50 against 3.31 ms) | AGPL-3.0 |
| depth | Depth-Anything-V2-Small, FP16 | none | 3.56 ms p50 model only, under the 12 ms slot; only the Small size is Apache-2.0 | Apache-2.0 |
| road segmentation | none, the road comes from math (ground plane and lane paint) | SegFormer-b0 Cityscapes (bench only) | SegFormer is non-commercial, so it was rejected for use; it stays a bench reference | NVIDIA Source Code License, non-commercial |
| lanes | math, `adas/perception/lane_cam.py` | none | no pretrained lane model was benched | not applicable |
| lights | math HSV classifier, `adas/perception/light_cam.py` | none | no model needed | not applicable |

Source of the latency and licence figures: `p10-bench-report.md`. The licences there are from memory of the
model cards and were not re-verified online. Check them before any release. The AGPL-3.0 licence of the
Ultralytics code is a release question for a commercial product, because an Enterprise licence exists.

Decision rule (`adas/perception/bench.py`, `verdict`): a pretrained model replaces a math module only if its
p99 is inside the slot budget, lower than the math p99, and its accuracy is higher. Accuracy against CARLA
truth is in `pacc-report.md` (421 frames from 5 sessions; Town10HD WetCloudyNoon s50 not collected): yolo26n recall 0.667 within 40 m, below the 0.8 exit, so no slot has been changed from math to a model by accuracy.

## 3. Math modules each model complements

| Model | Math module it feeds | What the math adds |
|---|---|---|
| yolo26n detect | `adas/perception/lift.py`, `adas/perception/imm.py`, `adas/prediction/predict.py` | box to 3D position, IMM tracking, lane-following prediction |
| Depth-Anything-V2-Small | `adas/perception/lift.py`, `adas/perception/ground.py`, `adas/perception/occupancy.py` | depth to point cloud, RANSAC ground plane, log-odds occupancy; objects COCO cannot name appear as points above the plane |
| none (road) | `adas/perception/lane_cam.py`, `adas/perception/ground.py` | paint ridge filter and cubic fit for lanes; plane for drivable space |
| all | `adas/safety/perception_health.py` | dark, blocked, frozen, latency, lane confidence and depth consistency monitors |

## 4. Depth scale fit

Pretrained depth is relative or mis-scaled in CARLA. The scale is fixed per frame by least squares
(`fit_depth_scale` in `adas/perception/bench.py`): the scale s minimises the squared difference between
s times the predicted depth and the flat-ground range on road pixels just ahead of the bumper. The formula is
s = (p . t) / (p . p), with p the predicted depth and t the flat-ground range. The test is
`adas/tests/test_bench.py::test_fit_depth_scale`. Accuracy after the fit (AbsRel within 50 m, exit <= 0.15) is
0.2126 (MISS, oracle-segmentation assisted; `pacc-report.md`). The fit selects its road pixels with the CARLA truth segmentation, and the
occupancy grid false-free rate uses the same oracle, so both metrics are labelled "oracle-segmentation
assisted" in the `perception_acc.py` output; the deployed stack has no learned road mask (no training is
allowed), so these two numbers are an upper bound on the deployed accuracy. The depth-versus-track consistency monitor `PH:depth` is the runtime guard against a
bad fit (`w2-route-health-report.md`).

Ground-plane fitting cost: `fit_ground_ransac` took 11.7 ms on 19200 points, so the wiring subsamples to
about 2000 points (`w2-geom-report.md`); the wired `geom_step` median is 2.3 ms at 640x480
(`w3-carla-report.md`).

## 5. Known limits

* COCO classes only. There is no lane, road, crosswalk or sign class in the detector. Classes COCO lacks are
  not detected; lanes, stop lines and lights come from math, and unnamed obstacles come from the ground plane.
* A cyclist is treated as a vehicle by the twin, so the VRU caution covers pedestrians only (`progress.md`,
  task T1+T2+T4).
* Live shadow coverage with yolo26n, 500 frames: non-empty on 42 % of frames; precision 1.0, recall 0.25,
  RMSE 0.14 m. The far lead was missed (`progress.md`). The roadmap exit recall is 0.667 vs >= 0.8, MISS (`pacc-report.md`).
* Depth measured as a model forward only, without pre and post processing, so the real pipeline is slower than
  the bench rows (`p10-bench-report.md`).
* FP16 TensorRT was not built; the engine is FP32 (`p10-bench-report.md`).
* Six-camera batching is not measured. Latency with CARLA Low running: yolo26n TRT p50 2.77 / p99 3.77 ms, DA-V2-Small FP16 p50 5.17 / p99 5.79 ms (`pacc-report.md`).
* Weather, night and rain robustness are not measured.
* Residual risk: a persistently wrong traffic-light colour cannot be detected with one camera. The light
  plausibility filter only rejects glitches shorter than n_green (3.0 s) and impossible sequences; a 5 s
  false green still runs the red in sim, and every true change to green is delayed by 3.0 s
  (`finalfix-report.md`, HARA H-14 and H-15).

## 6. Latency budget

Budgets are the roadmap shares, in `adas/perception/bench.py` (`BUDGET_MS`). Measured values are p50 and p99
on PC B (RTX 3080 Ti), CARLA off, synthetic frames, end to end for detect and forward only for depth and
segmentation (`p10-bench-report.md`).

| Slot | Budget ms | Measured p50 ms | Measured p99 ms | Candidate | Fits |
|---|---|---|---|---|---|
| detect | 8 | 2.08 | 2.18 | yolo26n TRT FP32, 1280x720 | yes |
| detect | 8 | 3.31 | 3.63 | yolo26n PyTorch FP32, 1280x720 | yes |
| depth | 12 | 3.56 | 3.86 | Depth-Anything-V2-Small FP16, 518x294 | yes (model only) |
| road seg | 10 | 3.74 | 5.01 | SegFormer-b0 FP16, 1024x512 (bench only) | yes (model only) |
| lanes | 5 | not measured | not measured | math | PENDING(pacc-report.md): no per-slot lane timing; the whole classic camera `cam_ms` is about 20 ms median (`m7-report.md`). A lane-only timer would close it |
| geometry (`geom_step`) | not set | 2.3 median | not measured | math | see `w3-carla-report.md` |
| total per tick | 35 | PENDING(pacc-report.md) | PENDING(pacc-report.md) | all slots with CARLA Low | PENDING(pacc-report.md): only detect and depth were timed with CARLA Low (2.77 and 5.17 ms p50); road seg and a whole-tick timing would close it |

Live detector latency with yolo26n during a CARLA run was a median of 5.5 ms (`progress.md`).

## 7. Safety link

A wrong or late AI output is covered by the hazards H-09 to H-13 in `adas/safety/docs/HARA_DRAFT.md`, and the
exit rows are in `adas/safety/docs/REQUIREMENTS_TRACE.md` section 6. The independent shield, AEB and
perception-health monitors do not trust the detector.
