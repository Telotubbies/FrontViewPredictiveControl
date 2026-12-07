"""Learned traffic-light state classifier inside the HD-map-predicted ROI strip [SIM-CARLA, not validated].

The HD map gives the head's (x, y) (height uncertain, pose uncertain), so the ROI is the image strip around the
mapped column over every plausible head height (same geometry as `light_cam.classify_light_strip`). A small CNN
(ResNet-18 backbone from timm via segmentation_models_pytorch's encoder weights, fine-tuned on CARLA crops by
adas/train/light_cls.py) reads the strip: classes red / yellow / green / none. The per-light temporal filter of
sensor_only.LightFilter stays in front of the decision.
"""
from __future__ import annotations

import numpy as np

from adas.planning.signals import LightColor

CROP_W, CROP_H = 64, 128
CLASSES = (LightColor.RED, LightColor.YELLOW, LightColor.GREEN, LightColor.UNKNOWN)


def build_net(pretrained: bool = False):
    import timm
    return timm.create_model("resnet18", pretrained=pretrained, num_classes=4, in_chans=3)


def crop_strip(rgb: np.ndarray, u: float, v_lo: float, v_hi: float, half_w: float) -> np.ndarray | None:
    import cv2
    h, w = rgb.shape[:2]
    u0, u1 = int(max(u - half_w, 0)), int(min(u + half_w + 1, w))
    v0, v1 = int(max(v_lo, 0)), int(min(v_hi + 1, h))
    if u1 - u0 < 6 or v1 - v0 < 6:
        return None
    return cv2.resize(rgb[v0:v1, u0:u1, :3], (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)


def to_tensor(crops: np.ndarray, torch):
    x = torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255.0
    m = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    s = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - m) / s


class LightCnn:
    def __init__(self, weights: str, device: str = "cuda") -> None:
        import torch
        self._t = torch
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.net = build_net(False).to(self.dev).eval()
        self.net.load_state_dict(torch.load(weights, map_location=self.dev, weights_only=True))

    def __call__(self, rgb: np.ndarray, u: float, v_lo: float, v_hi: float, half_w: float):
        c = crop_strip(rgb, u, v_lo, v_hi, half_w)
        if c is None:
            return LightColor.UNKNOWN, 0.0
        t = self._t
        with t.no_grad():
            p = t.softmax(self.net(to_tensor(c[None], t).to(self.dev)), 1)[0].cpu().numpy()
        i = int(p.argmax())
        return CLASSES[i], float(p[i])
