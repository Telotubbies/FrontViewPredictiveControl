"""Learned lane-marking segmentation front end for the geometric lane fit [SIM-CARLA, not validated].

A U-Net (segmentation_models_pytorch, MIT, ImageNet-pretrained ResNet-18 encoder) fine-tuned on CARLA
images with road-line masks from the semantic camera (OFFLINE labels, adas/train/lane_seg.py) replaces the
bright-ridge filter of `lane_cam.marking_points`; the robust polynomial fit, tracking and the EKF update stay.
The model runs on the GPU (or CPU) and may be exported to ONNX/TensorRT by adas/perception/gpu_runtime.py.
"""
from __future__ import annotations

import importlib.util

import numpy as np
from scipy.ndimage import map_coordinates

from adas.perception.lane_cam import LaneCamConfig, _grid

IN_W, IN_H = 640, 352


def have_smp() -> bool:
    return importlib.util.find_spec("segmentation_models_pytorch") is not None


def build_unet(pretrained: bool = False):
    import segmentation_models_pytorch as smp
    return smp.Unet("resnet18", encoder_weights="imagenet" if pretrained else None, classes=1)


class LaneSeg:
    """RGB (h, w, 3) uint8 -> marking probability (IN_H, IN_W) float32."""

    def __init__(self, weights: str, device: str = "cuda", fp16: bool = True) -> None:
        import torch
        self._t = torch
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        if self.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        self.net = build_unet(False).to(self.dev).eval()
        self.net.load_state_dict(torch.load(weights, map_location=self.dev, weights_only=True))
        if self.dev.type == "cuda":
            self.net = self.net.to(memory_format=torch.channels_last)
        self.fp16 = fp16 and self.dev.type == "cuda"
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def prepare(self, rgb: np.ndarray):
        t = self._t
        x = t.from_numpy(rgb).to(self.dev).permute(2, 0, 1)[None].float() / 255.0
        x = t.nn.functional.interpolate(x, size=(IN_H, IN_W), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        t = self._t
        with t.no_grad(), t.autocast(self.dev.type, dtype=t.float16, enabled=self.fp16):
            p = t.sigmoid(self.net(self.prepare(rgb)))[0, 0]
        return p.float().cpu().numpy()


def points_fn_from(model, thr: float = 0.5, fallback=None, min_points: int = 25):
    """`marking_points`-compatible callable: ridge centres of the learned probability on the ground grid."""
    def fn(rgb: np.ndarray, cfg: LaneCamConfig):
        h, w = rgb.shape[:2]
        x, y, rc = _grid(h, w, cfg)
        prob = model(rgb)
        sc = np.array([IN_H / h, IN_W / w]).reshape(2, *([1] * (rc.ndim - 1)))
        bev = np.nan_to_num(map_coordinates(prob, rc * sc, order=1, mode="constant", cval=0.0))
        peak = (bev > thr) & (bev >= np.roll(bev, 1, 1)) & (bev > np.roll(bev, -1, 1))
        i, j = np.nonzero(peak)
        if fallback is not None and len(i) < min_points:      # network sees no paint (unseen road style): classical ridge detector
            return fallback(rgb, cfg)
        return x[i], y[j]
    return fn
