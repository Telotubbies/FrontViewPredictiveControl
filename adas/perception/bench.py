"""P1.0 perception model bench: latency + accuracy metrics, model-agnostic. No training."""
import argparse
import glob
import json
import os
import time

import numpy as np

# Per-slot latency budget (ms, p99); detect+seg+lanes+depth leave margin under total.
BUDGET_MS = {"detect": 8.0, "road_seg": 10.0, "lanes": 5.0, "depth": 12.0, "total": 35.0}


def time_model(fn, frames, warmup=10):
    """Per-call latency in ms. fn must block until its result is ready (sync CUDA inside)."""
    if not len(frames):
        raise ValueError("no frames")
    for i in range(warmup):
        fn(frames[i % len(frames)])
    ts = []
    for f in frames:
        t0 = time.perf_counter()
        fn(f)
        ts.append((time.perf_counter() - t0) * 1e3)
    a = np.asarray(ts)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "mean": float(a.mean()), "n": len(ts)}


def detection_recall(pred_boxes, truth_boxes, max_range_m=40.0, match_radius_m=1.5):
    """Fraction of truth (x fwd, y lat [m]) within range matched 1:1 (greedy, nearest) by a pred."""
    truth = [t for t in truth_boxes if np.hypot(t[0], t[1]) <= max_range_m]
    if not truth:
        return 1.0
    free = list(pred_boxes)
    hit = 0
    for t in truth:
        d = [np.hypot(p[0] - t[0], p[1] - t[1]) for p in free]
        if d and min(d) <= match_radius_m:
            free.pop(int(np.argmin(d)))
            hit += 1
    return hit / len(truth)


def depth_absrel(pred, truth, max_m=50.0):
    """mean |pred-truth|/truth over valid truth pixels (0 < truth <= max_m); nan if none."""
    pred, truth = np.asarray(pred, float), np.asarray(truth, float)
    m = (truth > 0) & (truth <= max_m)
    if not m.any():
        return float("nan")
    return float(np.mean(np.abs(pred[m] - truth[m]) / truth[m]))


def fit_depth_scale(pred, truth_flat_ground):
    """Least-squares s minimising |s*pred - truth|^2 (truth = flat-ground IPM range on road px)."""
    p, t = np.asarray(pred, float).ravel(), np.asarray(truth_flat_ground, float).ravel()
    den = float(p @ p)
    return float(p @ t) / den if den > 0 else 1.0


def verdict(slot, p99, accuracy, baseline, higher_better=True):
    """Replace the math module only if within slot budget, faster, and more accurate."""
    better = accuracy > baseline["accuracy"] if higher_better else accuracy < baseline["accuracy"]
    ok = p99 <= BUDGET_MS[slot] and p99 < baseline["p99"] and better
    return "replace" if ok else "keep_math"


def _load(name):
    if name == "identity":
        return lambda f: f
    from ultralytics import YOLO  # only on the GPU box; e.g. --model yolo26n.pt
    m = YOLO(name)
    return lambda f: m.predict(f, verbose=False)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m adas.perception.bench")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.frames, "*.npy")))
    if files:
        frames = [np.load(p) for p in files]
    else:  # png/jpg need cv2 (present on the GPU box)
        import cv2
        files = sorted(glob.glob(os.path.join(a.frames, "*.png")) + glob.glob(os.path.join(a.frames, "*.jpg")))
        frames = [cv2.imread(p) for p in files]
    res = {"model": a.model, **time_model(_load(a.model), frames, a.warmup)}
    txt = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w", newline="\n") as f:
            f.write(txt)
    print(txt)
    return res


if __name__ == "__main__":
    main()
