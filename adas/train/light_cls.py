"""Fine-tune the traffic-light ROI classifier on CARLA crops (labels: actor light state, offline).

  python -m adas.train.light_cls build --data ~/fvpc_data/det/* --out ~/fvpc_data/lightcls/crops.npz
  python -m adas.train.light_cls train --crops ~/fvpc_data/lightcls/crops.npz --out ~/fvpc_models/light/resnet18.pth

Samples emulate the run-time ROI: the head's true (x, y) is jittered by the localisation error (lateral
N(0, 0.7 m), along N(0, 1.5 m)) and the strip spans head heights 2..7 m; heads that face away (found by comparing
the classical reader's agreement for both orientations) and far-off ROIs are labelled `none`. Split by drive.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import math
from pathlib import Path

import numpy as np

from adas.perception.light_learned import build_net, crop_strip, to_tensor
from adas.viz.camera_math import intrinsics, world_to_optical

log = logging.getLogger("adas.train.light_cls")
W, H, FOV = 1280, 720, 90.0
HEAD_Z_MIN, HEAD_Z_MAX = 2.0, 7.0
STATE_TO_CLASS = {0: 0, 1: 1, 2: 2}


def strip_of(p_world: np.ndarray, c2w: np.ndarray, K: np.ndarray, lat_sigma_m=1.0, yaw_sigma=0.035):
    o = world_to_optical(p_world[None, :], c2w)[0]
    if o[2] < 9.0 or o[2] > 70.0:
        return None
    f = float(K[0, 0])
    u = f * o[0] / o[2] + K[0, 2]
    vs = [K[1, 1] * world_to_optical(np.array([[p_world[0], p_world[1], z]]), c2w)[0, 1] / o[2] + K[1, 2]
          for z in (HEAD_Z_MAX, HEAD_Z_MIN)]
    return u, vs[0], vs[1], lat_sigma_m * f / o[2] + yaw_sigma * f, 0.3 * f / o[2], float(o[2])


def build(a) -> int:
    import cv2
    rng = np.random.default_rng(0)
    K = intrinsics(W, H, FOV)
    X, Y, D, FACE, DEP = [], [], [], [], []
    drives = [Path(x) for p in a.data for x in sorted(glob.glob(str(Path(p).expanduser()))) if (Path(x) / "lights").is_dir()]
    for di, d in enumerate(drives):
        for lf in sorted((d / "lights").glob("*.npz")):
            rows = np.load(lf)["boxes"]
            if rows.shape[1] < 9 or len(rows) == 0:
                continue
            ld = np.load(d / "lidar" / lf.name)
            c2w, ego = ld["cam_to_world"], ld["ego"]
            img = cv2.imread(str(d / "rgb" / f"{lf.stem}.jpg"))
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            fwd = np.array([math.cos(ego[2]), math.sin(ego[2])])
            for r in rows:
                if int(r[6]) not in STATE_TO_CLASS:
                    continue
                cos_f = float(np.dot([math.cos(r[8]), math.sin(r[8])], fwd))
                for _ in range(2):
                    jit = rng.normal(0, 1, 2) * np.array([1.5, 0.7])             # along, lateral (ego frame)
                    off = fwd * jit[0] + np.array([-fwd[1], fwd[0]]) * jit[1]
                    p = np.array([r[0] + off[0], r[1] + off[1], r[2]])
                    st = strip_of(p, c2w, K)
                    if st is None:
                        continue
                    u, v0, v1, hw, lamp, depth = st
                    crop = crop_strip(rgb, u, v0, v1, hw)
                    if crop is None:
                        continue
                    X.append(crop); Y.append(STATE_TO_CLASS[int(r[6])]); D.append(di); FACE.append(cos_f); DEP.append(depth)
                # negative: the ROI misses the head laterally by 3.5..7 m
                for _ in range(1):
                    side = rng.choice([-1, 1]) * rng.uniform(3.5, 7.0)
                    p = np.array([r[0] - fwd[1] * side, r[1] + fwd[0] * side, r[2]])
                    st = strip_of(p, c2w, K)
                    if st is None:
                        continue
                    crop = crop_strip(rgb, st[0], st[1], st[2], st[3])
                    if crop is not None:
                        X.append(crop); Y.append(3); D.append(di); FACE.append(0.0); DEP.append(0.0)
    X, Y, D, FACE, DEP = np.array(X), np.array(Y), np.array(D), np.array(FACE), np.array(DEP)
    # keep only clean positives: the head faces the ego (cos < -0.5), is within 40 m, and a bright saturated lamp of the
    # labelled colour is really in the crop (lit lamp seen); heads facing away / sideways become `none`, ambiguous
    # or invisible ones are dropped (a wrong colour label teaches nothing).
    def lamp(c, lab):
        x = c.astype(np.int16)
        ex = x[..., 0] - np.maximum(x[..., 1], x[..., 2]) if lab == 0 else (
            x[..., 1] - np.maximum(x[..., 0], x[..., 2]) if lab == 2 else np.minimum(x[..., 0], x[..., 1]) - x[..., 2])
        return float(np.sort(np.where(x.max(axis=-1) > 150, ex, 0).ravel())[-5:].mean())
    keep = np.ones(len(Y), bool)
    for i in np.flatnonzero(Y < 3):
        facing = FACE[i] < -0.5 and DEP[i] < 40.0
        if FACE[i] > -0.3:
            Y[i] = 3                                   # faces away or sideways: not a readable light
        elif not facing or lamp(X[i], int(Y[i])) < 40.0:
            keep[i] = False                            # ambiguous / lamp not visible
    X, Y, D = X[keep], Y[keep], D[keep]
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, Y=Y, D=D)
    log.warning("%d crops, class counts %s -> %s", len(X), np.bincount(Y, minlength=4).tolist(), out)
    return 0


def train(a) -> int:
    import torch
    d = np.load(Path(a.crops).expanduser())
    X, Y, D = d["X"], d["Y"], d["D"]
    val = (D % 5) == 4
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_net(True).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    tri = np.flatnonzero(~val)
    w = torch.tensor(1.0 / np.maximum(np.bincount(Y[~val], minlength=4), 1), dtype=torch.float32, device=dev)
    w = w / w.sum() * 4
    best = 0.0
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        net.train()
        np.random.shuffle(tri)
        for i in range(0, len(tri) - 63, 64):
            b = tri[i:i + 64]
            x = to_tensor(X[b], torch).to(dev)
            if np.random.rand() < 0.5:
                x = x * float(np.random.uniform(0.8, 1.2))
            loss = torch.nn.functional.cross_entropy(net(x), torch.from_numpy(Y[b]).to(dev), weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        vi = np.flatnonzero(val)
        with torch.no_grad():
            pred = np.concatenate([net(to_tensor(X[vi[i:i + 256]], torch).to(dev)).argmax(1).cpu().numpy() for i in range(0, len(vi), 256)]) if len(vi) else np.zeros(0, int)
        acc = float((pred == Y[vi]).mean()) if len(vi) else 0.0
        per = [float((pred[Y[vi] == c] == c).mean()) if np.any(Y[vi] == c) else float("nan") for c in range(4)]
        log.warning("ep %d val acc %.3f per-class (R,Y,G,none) %s", ep, acc, np.round(per, 2).tolist())
        if acc >= best:
            best = acc
            torch.save(net.state_dict(), out)
    (out.parent / (out.stem + ".json")).write_text(json.dumps(dict(val_acc=best, n_train=int((~val).sum()), n_val=int(val.sum()))))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", nargs="+", required=True)
    b.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--crops", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args(argv)
    return build(a) if a.cmd == "build" else train(a)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    raise SystemExit(main())
