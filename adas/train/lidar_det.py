"""Fine-tune / evaluate PointPillars on CARLA LiDAR with truth boxes as OFFLINE labels.

  python -m adas.train.lidar_det train --data ~/fvpc_data/det/* --init ~/fvpc_models/pointpillars/kitti_epoch_160.pth \
         --out ~/fvpc_models/pointpillars/carla_ft.pth --epochs 12
  python -m adas.train.lidar_det eval  --data ~/fvpc_data/det/* --weights ...   (BEV recall/precision/centre error)

Classes of the 3-class KITTI head: 0 Pedestrian <- CARLA walker, 2 Car <- CARLA vehicle (cyclist head unused).
The split is by drive (directory): every 5th drive is validation, never a random frame split.
"""
from __future__ import annotations

import argparse
import glob
import logging
import time
from pathlib import Path

import numpy as np
import torch

from adas.perception.pointpillars import (PC_RANGE, FocalLoss, PointPillars, carla_boxes_to_kitti,
                                          carla_to_kitti_pts)

log = logging.getLogger("adas.train.lidar_det")
MIN_PTS = 5
CLASS_MAP = {0: 2, 1: 0}          # CARLA class id -> KITTI head index


def points_in_boxes(pts: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Count of points inside each KITTI box (x, y, z_bottom, w, l, h, yaw)."""
    out = np.zeros(len(b), int)
    for i, (x, y, z, w, l, h, yaw) in enumerate(b):
        c, s = np.cos(-yaw), np.sin(-yaw)
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        lx, ly = c * dx - s * dy, s * dx + c * dy
        out[i] = int(np.sum((np.abs(lx) < l / 2) & (np.abs(ly) < w / 2) & (pts[:, 2] > z) & (pts[:, 2] < z + h)))
    return out


def load_frame(f: str | Path):
    d = np.load(f)
    pts = carla_to_kitti_pts(d["pts"].astype(np.float32))
    raw = d["boxes"]
    if len(raw):
        b = carla_boxes_to_kitti(raw[:, :7])
        lab = np.array([CLASS_MAP[int(c)] for c in raw[:, 7]])
        inr = (b[:, 0] > PC_RANGE[0]) & (b[:, 0] < PC_RANGE[3]) & (np.abs(b[:, 1]) < PC_RANGE[4])
        b, lab = b[inr], lab[inr]
        if len(b):
            keep = points_in_boxes(pts, b) >= MIN_PTS
            b, lab = b[keep], lab[keep]
    else:
        b, lab = np.zeros((0, 7), np.float32), np.zeros(0, int)
    return pts, b.astype(np.float32), lab


def list_drives(patterns) -> list[Path]:
    out = []
    for p in patterns:
        out += [Path(x) for x in sorted(glob.glob(str(Path(p).expanduser()))) if (Path(x) / "lidar").is_dir() and (Path(x) / "meta.json").exists()]
    return out


def split(drives: list[Path]):
    val = [d for i, d in enumerate(drives) if i % 5 == 4]
    return [d for d in drives if d not in val], val


class DetSet(torch.utils.data.Dataset):
    def __init__(self, drives, train: bool) -> None:
        self.files = [f for d in drives for f in sorted((d / "lidar").glob("*.npz"))]
        self.train = train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        pts, b, lab = load_frame(self.files[i])
        if self.train:
            rng = np.random.default_rng()
            if rng.random() < 0.5:                       # mirror
                pts[:, 1] *= -1
                b[:, 1] *= -1
                b[:, 6] *= -1
            th = rng.uniform(-0.1, 0.1)                  # small yaw jitter
            c, s = np.cos(th), np.sin(th)
            R = np.array([[c, -s], [s, c]], np.float32)
            pts[:, :2] = pts[:, :2] @ R.T
            b[:, :2] = b[:, :2] @ R.T
            b[:, 6] += th
            pts = pts[rng.random(len(pts)) > 0.05]
        return torch.from_numpy(pts), torch.from_numpy(b), torch.from_numpy(lab.astype(np.int64))


def collate(items):
    return [x[0] for x in items], [x[1] for x in items], [x[2] for x in items]


def evaluate(net: PointPillars, drives, dev, score_thr=0.3, max_frames=400) -> dict:
    ds = DetSet(drives, False)
    idx = np.linspace(0, len(ds) - 1, min(len(ds), max_frames)).astype(int) if len(ds) else []
    net.eval()
    net.score_thr = score_thr
    net.cls_thr = torch.tensor([min(score_thr, 0.15), score_thr, score_thr])
    tp = fp = fn = 0
    err = []
    tp_c = {0: 0, 2: 0}; gt_c = {0: 0, 2: 0}
    for i in idx:
        pts, b, lab = ds[i]
        with torch.no_grad():
            r = net([pts.to(dev)], mode="test")[0]
        det, dl = r["lidar_bboxes"], r["labels"]
        used = set()
        for g, gl in zip(b.numpy(), lab.numpy()):
            gt_c[int(gl)] += 1
            best, bd = None, 2.0 if gl == 2 else 1.0
            for j, (d, c) in enumerate(zip(det, dl)):
                if j in used or c != gl:
                    continue
                dist = float(np.hypot(d[0] - g[0], d[1] - g[1]))
                if dist < bd:
                    best, bd = j, dist
            if best is None:
                fn += 1
            else:
                tp += 1
                tp_c[int(gl)] += 1
                used.add(best)
                err.append(bd)
        fp += len(det) - len(used)
    p = tp / max(1, tp + fp)
    r_ = tp / max(1, tp + fn)
    return dict(frames=len(idx), precision=p, recall=r_, centre_err_m=float(np.mean(err)) if err else float("nan"),
                recall_car=tp_c[2] / max(1, gt_c[2]), recall_ped=tp_c[0] / max(1, gt_c[0]), tp=tp, fp=fp, fn=fn)


def train(a) -> int:
    dev = torch.device("cuda")
    drives = list_drives(a.data)
    tr, va = split(drives)
    log.warning("drives: %d train, %d val", len(tr), len(va))
    net = PointPillars().to(dev)
    if a.init:
        net.load_state_dict(torch.load(Path(a.init).expanduser(), map_location=dev, weights_only=True))
    tset = DetSet(tr, True)
    # frames with walkers are rare: sample them 4x
    w = np.ones(len(tset))
    for i, f in enumerate(tset.files):
        b = np.load(f)["boxes"]
        if len(b) and np.any(b[:, 7] == 1):
            w[i] = 4.0
    sampler = torch.utils.data.WeightedRandomSampler(w, len(w), replacement=True)
    dl = torch.utils.data.DataLoader(tset, batch_size=a.bs, sampler=sampler, num_workers=4,
                                     collate_fn=collate, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.95, 0.99), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    loss_fn = FocalLoss()
    scaler = torch.amp.GradScaler()
    best = -1.0
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        net.train()
        if a.freeze_bn:                                # batch 4 gives noisy BN statistics: keep the pretrained ones
            for m in net.modules():
                if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                    m.eval()
        t0, tot = time.time(), 0.0
        for pts, gtb, gtl in dl:
            pts = [p.to(dev) for p in pts]
            gtb = [g.to(dev) for g in gtb]
            gtl = [g.to(dev) for g in gtl]
            with torch.autocast("cuda", dtype=torch.float16):
                cls, reg, dire, tgt = net(pts, mode="train", batched_gt_bboxes=gtb, batched_gt_labels=gtl)
            cls = cls.permute(0, 2, 3, 1).reshape(-1, net.nclasses).float()
            reg = reg.permute(0, 2, 3, 1).reshape(-1, 7).float()
            dire = dire.permute(0, 2, 3, 1).reshape(-1, 2).float()
            lw = tgt["label_w"].reshape(-1) > 0
            pos = tgt["reg_w"].reshape(-1) > 0
            lab = tgt["labels"].reshape(-1)
            ld = loss_fn(cls[lw], reg[pos], dire[pos], lab[lw], int(pos.sum()), tgt["reg"].reshape(-1, 7)[pos],
                         tgt["dir"].reshape(-1)[pos])
            opt.zero_grad(set_to_none=True)
            scaler.scale(ld["total_loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(ld["total_loss"])
        m = evaluate(net, va, dev) if va else {}
        score = m.get("recall", 0.0) * m.get("precision", 0.0)
        log.warning("ep %d loss %.3f  %.0fs  val %s", ep, tot / max(1, len(dl)), time.time() - t0,
                    {k: round(v, 3) for k, v in m.items()})
        if score >= best:
            best = score
            torch.save(net.state_dict(), out)
    log.warning("best val recall*precision %.3f -> %s", best, out)
    return 0


def evaluate_cli(a) -> int:
    dev = torch.device("cuda")
    net = PointPillars().to(dev)
    net.load_state_dict(torch.load(Path(a.weights).expanduser(), map_location=dev, weights_only=True))
    _, va = split(list_drives(a.data))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in evaluate(net, va, dev, a.thr).items()})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--init", default=None)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--bs", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--freeze-bn", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--thr", type=float, default=0.3)
    a = ap.parse_args(argv)
    return train(a) if a.cmd == "train" else evaluate_cli(a)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    raise SystemExit(main())
