# Model cards (pretrained models used as shipped)

Status: draft of 4 Dec 2026. No model here was trained or fine-tuned by this project. Latency is from
`p10-bench-report.md` (PC B, RTX 3080 Ti, CARLA off, synthetic frames) unless another file is named.
Source URLs and licences are from memory of the vendor pages and were not re-verified online; check before release.
Accuracy on CARLA frames is in `pacc-report.md` (421 frames from 5 sessions; Town10HD WetCloudyNoon s50 not collected) for yolo26n and Depth-Anything-V2-Small; SegFormer-b0 was not measured on CARLA.

## Model: yolo26n (object detection)

* Source URL: https://docs.ultralytics.com/models/yolo26/ (code: https://github.com/ultralytics/ultralytics)
* Licence: AGPL-3.0 (an Enterprise licence exists)
* Version and weights file: ultralytics 8.4.226, `models/yolo26n.pt` (5.5 MB), COCO classes as shipped
* Input size: 1280x720 and 800x600 benched, imgsz 640
* Export format: PyTorch `.pt`; ONNX `yolo26n.onnx` (9.9 MB, NMS-free output of shape (N,6)); TensorRT FP32 engine `yolo26n.engine` (167 MB)
* Measured latency: TensorRT FP32 2.08 ms p50, 2.14 ms p95, 2.18 ms p99 at 1280x720; PyTorch FP32 3.31 ms p50, 3.63 ms p99. Live in CARLA, median 5.5 ms (`progress.md`). With CARLA Low running: TensorRT p50 2.77 ms, p99 3.77 ms (`pacc-report.md`)
* Intended use: front-camera detection of vehicles, pedestrians and bicycles for tracking, prediction and shadow comparison in a simulator
* Out-of-scope use: any real vehicle; lane, road, sign or crosswalk detection (no such class); use as the only safety input
* Known failure modes: misses far objects (live recall 0.25 on 500 frames, `progress.md`); sees off-path cars the route truth does not list; COCO classes only; weather and night not measured; FP16 TensorRT not built

## Model: Depth-Anything-V2-Small (monocular depth)

* Source URL: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf
* Licence: Apache-2.0 (the Small size only; Base, Large and Giant are CC-BY-NC-4.0)
* Version and weights file: Hugging Face `transformers` checkpoint, 24.8 M parameters, about 99 MB FP32
* Input size: 518x294
* Export format: Hugging Face PyTorch, run in FP16; no ONNX or TensorRT export built
* Measured latency: 3.56 ms p50, 3.82 ms p95, 3.86 ms p99, model forward only on random tensors, so pre and post processing are not counted
* Intended use: relative depth for the lift, ground-plane and occupancy math, with a per-frame scale fit to flat-ground range
* Out-of-scope use: metric depth without the scale fit; any real vehicle; a sole obstacle detector
* Known failure modes: relative or mis-scaled depth in CARLA (the reason for the fit); AbsRel after the fit 0.2126 vs exit <= 0.15, MISS, oracle-segmentation assisted (`pacc-report.md`); the fit assumes flat ground and road pixels ahead of the bumper; sky, glass and night not measured

## Model: SegFormer-b0 Cityscapes (road segmentation, bench only)

* Source URL: https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024
* Licence: NVIDIA Source Code License, non-commercial research; the weights also carry the Cityscapes terms, which are non-commercial. It was rejected for use and is not part of the shipped stack.
* Version and weights file: Hugging Face `transformers` checkpoint, 3.7 M parameters, about 15 MB
* Input size: 1024x512
* Export format: Hugging Face PyTorch, run in FP16; no export built
* Measured latency: 3.74 ms p50, 3.98 ms p95, 5.01 ms p99, model forward only
* Intended use: latency reference in the bench, so the math road module can be compared
* Out-of-scope use: any use in the shipped stack or in a commercial product, because of the licence
* Known failure modes: not measured on CARLA frames (no road-seg accuracy in `pacc-report.md`); Cityscapes domain differs from CARLA; PIDNet-S was not tried because no package was available

## Not covered

The own-trained segmentation model was cancelled and is not documented here (`progress.md`). Math modules
(lane_cam, light_cam, lift, ground, occupancy, imm) have no model card because they have no weights.
