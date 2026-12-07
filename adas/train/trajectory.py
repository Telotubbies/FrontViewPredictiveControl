"""Train / evaluate the learned trajectory predictor on CARLA NPC tracks (no RL), compare with IDM/CTRV.

  python -m adas.train.trajectory train --data ~/fvpc_data/det/* --lanes ~/fvpc_data/map_lanes --out ~/fvpc_models/pred/mtr_lite.pth
  python -m adas.train.trajectory eval  --data ... --lanes ... --weights ...

Windows: 2 s history -> 4 s future at 0.1 s, every 0.5 s along each track; vehicles moving > 0.5 m/s and
pedestrians. Split by drive (every 5th drive validation). Metrics: ADE / FDE of the most probable mode, minADE@3.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from adas.prediction.learned import DT, H, K, T, build_net, encode

log = logging.getLogger("adas.train.trajectory")
STRIDE_TICKS = 2      # 20 Hz ticks per 0.1 s sample


def load_lanes(lane_dir: str, town: str):
    f = Path(lane_dir).expanduser() / f"{town}.npz"
    d = np.load(f)
    return [d[k] for k in d.files]


def windows(drive: Path, lanes, every_s: float = 0.5, max_per_drive: int = 4000):
    tr = np.load(drive / "tracks.npz")["tracks"]          # frame,id,cls,x,y,yaw,vx,vy,is_ego
    out = []
    ids = np.unique(tr[:, 1])
    rng = np.random.default_rng(0)
    # polylines subsampled for the nearest-lane search
    for i in ids:
        a = tr[tr[:, 1] == i]
        a = a[np.argsort(a[:, 0])]
        if len(a) < (H + T) * STRIDE_TICKS + 1:
            continue
        fr = a[:, 0].astype(int)
        if np.any(np.diff(fr) != 1):
            continue
        xy = a[:, 3:5][::STRIDE_TICKS]
        yaw = a[:, 5][::STRIDE_TICKS]
        for t0 in range(H - 1, len(xy) - T, int(every_s / DT)):
            hist, fut = xy[t0 - H + 1:t0 + 1], xy[t0 + 1:t0 + 1 + T]
            v = np.hypot(*(hist[-1] - hist[-4])) / (3 * DT)
            kind = int(a[0, 2])
            if (kind == 0 and v < 0.5) or (kind == 1 and v < 0.2):
                continue
            yw = float(np.arctan2(hist[-1, 1] - hist[-3, 1], hist[-1, 0] - hist[-3, 0])) if v > 0.5 else float(yaw[t0])
            near = nearest_lanes(hist[-1], lanes)
            out.append((hist.astype(np.float32), yw, near, kind, fut.astype(np.float32)))
    rng.shuffle(out)
    return out[:max_per_drive]


def nearest_lanes(p, lanes, n=8):
    d = [float(np.min(np.hypot(*(ln[::3] - p).T))) for ln in lanes]
    return [lanes[i] for i in np.argsort(d)[:n]]


class TrajSet(torch.utils.data.Dataset):
    def __init__(self, items) -> None:
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        hist, yw, lanes, kind, fut = self.items[i]
        h, la, k, R, o = encode(hist.astype(float), yw, lanes, kind)
        f = ((fut - o) @ R.T).astype(np.float32)
        return torch.from_numpy(h), torch.from_numpy(la), torch.tensor(k), torch.from_numpy(f)


def collect(patterns, lane_dir):
    tr, va = [], []
    ds = []
    for p in patterns:
        ds += [Path(x) for x in sorted(glob.glob(str(Path(p).expanduser()))) if (Path(x) / "tracks.npz").exists()]
    cache = {}
    for i, d in enumerate(ds):
        town = json.loads((d / "meta.json").read_text())["map"]
        if town not in cache:
            cache[town] = load_lanes(lane_dir, town)
        (va if i % 5 == 4 else tr).extend(windows(d, cache[town]))
    return tr, va




def baseline_eval(items, n=2000):
    """IDM / CTRV `predict()` of the stack on the same windows (world frame)."""
    from adas.perception.ai_detector import ObjClass
    from adas.prediction.predict import predict
    ades, fdes, mins = [], [], []
    for hist, yw, lanes, kind, fut in items[:n]:
        v = (hist[-1] - hist[-2]) / DT
        w = (np.arctan2(*(hist[-1] - hist[-2])[::-1]) - np.arctan2(*(hist[-2] - hist[-3])[::-1]))
        w = (w + np.pi) % (2 * np.pi) - np.pi
        tr = SimpleNamespace(x=float(hist[-1, 0]), y=float(hist[-1, 1]), vx=float(v[0]), vy=float(v[1]),
                             cls=ObjClass.PEDESTRIAN if kind == 1 else ObjClass.CAR, yaw_rate=float(w / DT))
        modes = predict(tr, lanes, horizon=T * DT, dt=DT, k=K)
        best = max(modes, key=lambda m: m.prob)
        e = np.hypot(*(best.xy - fut).T)
        ades.append(e.mean()); fdes.append(e[-1])
        mins.append(min(np.hypot(*(m.xy - fut).T).mean() for m in modes))
    return dict(ade=float(np.mean(ades)), fde=float(np.mean(fdes)), min_ade_k=float(np.mean(mins)), n=len(ades))


def model_eval(net, items, dev):
    ds = TrajSet(items)
    ades, fdes, mins = [], [], []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(ds), 256):
            b = [ds[j] for j in range(i, min(len(ds), i + 256))]
            h, la, k, f = (torch.stack(x).to(dev) for x in zip(*b))
            tr, lg = net(h, la, k)
            e = torch.linalg.norm(tr - f[:, None], dim=-1)               # (b, K, T)
            top = lg.argmax(1)
            et = e[torch.arange(len(e)), top]
            ades += et.mean(1).tolist(); fdes += et[:, -1].tolist(); mins += e.mean(2).min(1)[0].tolist()
    return dict(ade=float(np.mean(ades)), fde=float(np.mean(fdes)), min_ade_k=float(np.mean(mins)), n=len(ades))


def train(a) -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va = collect(a.data, a.lanes)
    log.warning("windows %d train / %d val", len(tr), len(va))
    log.warning("baseline IDM/CTRV on val: %s", baseline_eval(va))
    net = build_net().to(dev)
    dl = torch.utils.data.DataLoader(TrajSet(tr), batch_size=128, shuffle=True, num_workers=4, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl))
    best = 1e9
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for h, la, k, f in dl:
            h, la, k, f = h.to(dev), la.to(dev), k.to(dev), f.to(dev)
            tr_, lg = net(h, la, k)
            e = torch.linalg.norm(tr_ - f[:, None], dim=-1).mean(2)       # (b, K)
            win = e.argmin(1)
            reg = e[torch.arange(len(e)), win].mean()
            ce = torch.nn.functional.cross_entropy(lg, win)
            loss = reg + 0.5 * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss)
        m = model_eval(net, va, dev)
        log.warning("ep %d loss %.3f %.0fs val %s", ep, tot / len(dl), time.time() - t0, {k_: round(v, 3) for k_, v in m.items()})
        if m["ade"] < best:
            best = m["ade"]
            torch.save(net.state_dict(), out)
    log.warning("best val ADE %.3f -> %s", best, out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("train", "eval"):
        p = sub.add_parser(n)
        p.add_argument("--data", nargs="+", required=True)
        p.add_argument("--lanes", required=True)
    sub.choices["train"].add_argument("--out", required=True)
    sub.choices["train"].add_argument("--epochs", type=int, default=30)
    sub.choices["train"].add_argument("--lr", type=float, default=2e-3)
    sub.choices["eval"].add_argument("--weights", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        return train(a)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, va = collect(a.data, a.lanes)
    net = build_net().to(dev)
    net.load_state_dict(torch.load(Path(a.weights).expanduser(), map_location=dev, weights_only=True))
    print("baseline", baseline_eval(va))
    print("learned ", model_eval(net, va, dev))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    raise SystemExit(main())
