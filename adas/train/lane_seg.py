"""Fine-tune the lane-marking U-Net on CARLA drives (labels: road-line tag 24 of the semantic camera).

  python -m adas.train.lane_seg train --data ~/fvpc_data/det/* --out ~/fvpc_models/lane/unet_r18.pth --epochs 15
  python -m adas.train.lane_seg eval  --data ~/fvpc_data/det/* --weights ~/fvpc_models/lane/unet_r18.pth

Split by drive (every 5th drive = validation). Metric: pixel IoU of the marking mask.
"""
from __future__ import annotations

import argparse
import glob
import logging
import time
from pathlib import Path

import numpy as np
import torch

from adas.perception.lane_learned import IN_H, IN_W, build_unet

log = logging.getLogger("adas.train.lane_seg")
ROAD_LINE_TAG = 24


def drives(patterns):
    out = []
    for p in patterns:
        out += [Path(x) for x in sorted(glob.glob(str(Path(p).expanduser()))) if (Path(x) / "seg").is_dir() and (Path(x) / "meta.json").exists()]
    return out


class LaneSet(torch.utils.data.Dataset):
    def __init__(self, ds, train: bool) -> None:
        self.items = [(d / "rgb" / f"{f.stem}.jpg", f) for d in ds for f in sorted((d / "seg").glob("*.png"))]
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import cv2
        rgb_f, seg_f = self.items[i]
        img = cv2.cvtColor(cv2.imread(str(rgb_f)), cv2.COLOR_BGR2RGB)
        seg = cv2.imread(str(seg_f), cv2.IMREAD_UNCHANGED)
        mask = (seg == ROAD_LINE_TAG).astype(np.uint8)
        img = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (IN_W, IN_H), interpolation=cv2.INTER_NEAREST)
        if self.train:
            rng = np.random.default_rng()
            img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        return x, torch.from_numpy(mask)[None].float()


def iou(net, ds, dev, max_n=300):
    net.eval()
    n = len(ds)
    idx = np.linspace(0, n - 1, min(n, max_n)).astype(int) if n else []
    inter = union = 0.0
    with torch.no_grad():
        for i in idx:
            x, y = ds[i]
            p = torch.sigmoid(net(x[None].to(dev)))[0].cpu() > 0.5
            inter += float((p & (y > 0.5)).sum())
            union += float((p | (y > 0.5)).sum())
    return inter / max(1.0, union)


def train(a) -> int:
    dev = torch.device("cuda")
    ds = drives(a.data)
    va = [d for i, d in enumerate(ds) if i % 5 == 4]
    tr = [d for d in ds if d not in va]
    log.warning("drives %d train / %d val", len(tr), len(va))
    net = build_unet(pretrained=True).to(dev)
    dl = torch.utils.data.DataLoader(LaneSet(tr, True), batch_size=a.bs, shuffle=True, num_workers=6, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    vset = LaneSet(va, False)
    for ep in range(a.epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lo = net(x)
            lo = lo.float()
            p = torch.sigmoid(lo)
            dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lo, y, pos_weight=torch.tensor(8.0, device=dev)) + dice
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        m = iou(net, vset, dev) if len(vset) else 0.0
        log.warning("ep %d loss %.3f  val IoU %.3f  %.0fs", ep, tot / max(1, len(dl)), m, time.time() - t0)
        if m >= best:
            best = m
            torch.save(net.state_dict(), out)
    log.warning("best val IoU %.3f -> %s", best, out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--bs", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    e = sub.add_parser("eval")
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--weights", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        return train(a)
    dev = torch.device("cuda")
    net = build_unet(False).to(dev)
    net.load_state_dict(torch.load(Path(a.weights).expanduser(), map_location=dev, weights_only=True))
    ds = drives(a.data)
    print("val IoU", iou(net, LaneSet([d for i, d in enumerate(ds) if i % 5 == 4], False), dev))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    raise SystemExit(main())
