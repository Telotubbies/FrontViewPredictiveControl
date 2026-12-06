"""P1/P2/P3 perception exit numbers against CARLA truth (measure only; no tuning, no training).

Frames come from adas.eval.collect_truth. Ego frame = ego actor origin, x forward, y right, z up;
the front camera sits at (CAM_X, 0, CAM_Z) with no pitch (the rig collect_truth builds).
Pure metric functions first (unit-tested); the runner at the bottom needs the models (PC B GPU).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from dataclasses import replace

import numpy as np

from adas.perception.occupancy import FREE, OccConfig, cell_state

CAM_X, CAM_Z, FOV = 1.5, 1.6, 90.0
OBJ_TAGS = (12, 13, 14, 15, 16, 18, 19)       # CARLA semantic tags of pedestrians and vehicles
ROAD_TAGS = (1, 24)                           # road, road line
IOU_MIN = 0.3
DEPTH_CAP_M = 200.0
DEPTH_IN = (294, 518)            # model input (h, w), multiples of 14, as benchmarked


# ---------------------------------------------------------------- geometry / matching
def iou_xyxy(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match_2d(det_boxes, truth_boxes, iou_min: float = IOU_MIN) -> list[tuple[int, int]]:
    """Greedy one-to-one (det index, truth index) pairs by descending IoU."""
    cand = sorted(((iou_xyxy(d, t), i, j) for i, d in enumerate(det_boxes)
                   for j, t in enumerate(truth_boxes)), reverse=True)
    used_d, used_t, out = set(), set(), []
    for v, i, j in cand:
        if v >= iou_min and i not in used_d and j not in used_t:
            used_d.add(i), used_t.add(j), out.append((i, j))
    return out


def recall_2d(det_boxes, truth_boxes) -> tuple[int, int]:
    return len(match_2d(det_boxes, truth_boxes)), len(truth_boxes)


def box2d_from_optical(corners, K, w: int, h: int, near: float = 0.5):
    """Clipped image box of 3D corners (optical right, down, forward); None if any is behind."""
    c = np.asarray(corners, float)
    if (c[:, 2] < near).any():
        return None
    u = K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2]
    v = K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]
    b = (max(u.min(), 0.0), max(v.min(), 0.0), min(u.max(), w - 1.0), min(v.max(), h - 1.0))
    return b if b[2] > b[0] and b[3] > b[1] else None


def world_to_ego(xy, origin, yaw):
    """(n,2) world -> ego frame (x forward, y right) for an ego at origin with yaw [rad]."""
    d = np.asarray(xy, float).reshape(-1, 2) - np.asarray(origin, float)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def ego_to_world(xy, origin, yaw):
    p = np.asarray(xy, float).reshape(-1, 2)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]], axis=1) + np.asarray(origin, float)


def box_corners_world(c, ext, yaw_deg):
    """8 corners (world) of an oriented box: centre c (3), half extents ext (3), yaw [deg]."""
    y = math.radians(yaw_deg)
    sx, sy, sz = np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij")
    loc = np.stack([sx.ravel() * ext[0], sy.ravel() * ext[1], sz.ravel() * ext[2]], axis=1)
    xy = ego_to_world(loc[:, :2], (0.0, 0.0), y) + np.asarray(c[:2], float)
    return np.column_stack([xy, loc[:, 2] + c[2]])


# ---------------------------------------------------------------- numeric metrics
def bev_rmse(errs) -> float:
    e = np.asarray(errs, float).reshape(-1, 2)
    return float(math.sqrt(np.mean(np.sum(e ** 2, axis=1)))) if len(e) else float("nan")


def ground_zdepth(v, K, cam_z: float = CAM_Z):
    """Optical z-depth of the flat ground seen at image row v (nan at or above the horizon)."""
    v = np.asarray(v, float)
    dv = v - K[1, 2]
    return np.where(dv > 1e-6, cam_z * K[1, 1] / np.where(dv > 1e-6, dv, 1.0), np.nan)


def fit_inverse_depth(disp, z) -> tuple[float, float]:
    """Least squares disp = a / z + b (relative-disparity model vs flat-ground range)."""
    A = np.column_stack([1.0 / np.asarray(z, float).ravel(), np.ones(np.size(z))])
    a, b = np.linalg.lstsq(A, np.asarray(disp, float).ravel(), rcond=None)[0]
    return float(a), float(b)


def disp_to_depth(disp, a: float, b: float, cap: float = DEPTH_CAP_M):
    inv = (np.asarray(disp, float) - b) / a
    return np.where(inv > 1.0 / cap, 1.0 / np.maximum(inv, 1e-12), cap)


def lane_boundaries_at(e_y, e_psi, kappa, width, x):
    """(left y, right y) at ego-frame x of a LaneEstimate (y right); inverse of lane_cam._estimate."""
    cos = math.cos(e_psi)
    c0, c1, c2 = -e_y / cos, -math.tan(e_psi), kappa / (2.0 * cos ** 3)
    centre, half = c0 + c1 * x + c2 * x * x, 0.5 * width / cos
    return centre - half, centre + half


def boundary_y_at(pts, x: float) -> float:
    p = np.asarray(pts, float)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 2:
        return float("nan")
    p = p[np.argsort(p[:, 0])]
    return float(np.interp(x, p[:, 0], p[:, 1])) if p[0, 0] <= x <= p[-1, 0] else float("nan")


def lane_error(est, truth) -> float:
    return float(np.mean(np.abs(np.asarray(est, float) - np.asarray(truth, float))))


def rasterize_boxes(cfg: OccConfig, boxes) -> np.ndarray:
    """Bool occupancy of oriented footprints (x, y, length, width, yaw_rad) in the ego grid."""
    nx, ny = cfg.shape
    X, Y = np.meshgrid(cfg.x_min + (np.arange(nx) + 0.5) * cfg.res,
                       cfg.y_min + (np.arange(ny) + 0.5) * cfg.res, indexing="ij")
    occ = np.zeros((nx, ny), bool)
    for x, y, length, width, yaw in boxes:
        c, s = math.cos(yaw), math.sin(yaw)
        u, v = c * (X - x) + s * (Y - y), -s * (X - x) + c * (Y - y)
        occ |= (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2)
    return occ


def false_free_counts(grid, truth_occ, corridor) -> tuple[int, int]:
    """(truly occupied corridor cells called FREE, truly occupied corridor cells)."""
    c, (nx, ny) = grid.cfg, grid.logodds.shape
    x = c.x_min + (np.arange(nx) + 0.5) * c.res
    y = c.y_min + (np.arange(ny) + 0.5) * c.res
    box = ((x >= corridor[0]) & (x <= corridor[1]))[:, None] & ((y >= corridor[2]) & (y <= corridor[3]))[None, :]
    truth = np.asarray(truth_occ, bool) & box
    return int((truth & (cell_state(grid) == FREE)).sum()), int(truth.sum())


def verdict(value: float, exit_: float, higher_better: bool = True, strict: bool = False) -> str:
    if not np.isfinite(value):
        return "NO-DATA"
    if higher_better:
        return "PASS" if (value > exit_ if strict else value >= exit_) else "MISS"
    return "PASS" if (value < exit_ if strict else value <= exit_) else "MISS"


def pctl(a, q) -> float:
    return float(np.percentile(a, q)) if len(a) else float("nan")


# ---------------------------------------------------------------- runner (needs models + frames)
class Models:
    """yolo26n (TensorRT engine when given) via the stack's AIDetector, and DA-V2-Small FP16."""

    def __init__(self, yolo_path: str, depth_id: str = "depth-anything/Depth-Anything-V2-Small-hf"):
        import torch
        from transformers import AutoModelForDepthEstimation
        from adas.perception.ai_detector import AIDetector, AIDetectorConfig
        self.torch = torch
        self.det = AIDetector(AIDetectorConfig(backend="ultralytics", model_path=yolo_path))
        if self.det.active_backend != "ultralytics":
            raise RuntimeError(f"detector backend {self.det.active_backend!r}, model {yolo_path!r}")
        self.net = AutoModelForDepthEstimation.from_pretrained(
            depth_id, torch_dtype=torch.float16, cache_dir=os.environ.get("HF_CACHE", None)).cuda().eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def detect(self, rgb):
        return self.det.detect(rgb)

    def disparity(self, rgb) -> np.ndarray:
        """Relative disparity at the image size (float32); the model output is not metric."""
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float() / 255.0
            x = t.nn.functional.interpolate(x, size=DEPTH_IN, mode="bilinear", align_corners=False)
            x = ((x - self.mean) / self.std).half()
            d = self.net(pixel_values=x).predicted_depth[None]
            d = t.nn.functional.interpolate(d, size=rgb.shape[:2], mode="bilinear", align_corners=False)
            out = d[0, 0].float().cpu().numpy()
        return out


def time_models(models: Models, rgb, n_warm: int = 3) -> tuple[float, float]:
    """(yolo ms, depth ms) of one frame, end to end including pre/post-processing."""
    import time
    for _ in range(n_warm if not getattr(models, "_warm", False) else 0):
        models.detect(rgb), models.disparity(rgb)
    models._warm = True
    t0 = time.perf_counter(); models.detect(rgb); t1 = time.perf_counter()
    models.disparity(rgb); models.torch.cuda.synchronize(); t2 = time.perf_counter()
    return (t1 - t0) * 1e3, (t2 - t1) * 1e3


def load_frame(path: str):
    z = np.load(path, allow_pickle=False)
    return z["rgb"], z["depth"].astype(np.float32), z["seg"], json.loads(str(z["meta"]))


def truth_objects(meta, K, w, h, depth, seg, max_r: float = 60.0):
    """Truth actors in the ego frame with their 2D box and a visibility flag."""
    ego = meta["ego"]
    o, yaw = (ego["x"], ego["y"]), math.radians(ego["yaw_deg"])
    inv = np.linalg.inv(np.array(meta["cam_to_world"]))
    out = []
    for a in meta["actors"]:
        if a["id"] == ego["id"]:
            continue
        xy = world_to_ego([a["c"][:2]], o, yaw)[0]
        r = float(math.hypot(*xy))
        if r > max_r or xy[0] < 1.0:
            continue
        cw = box_corners_world(a["c"], a["ext"], a["yaw_deg"])
        co = (inv @ np.c_[cw, np.ones(8)].T).T[:, :3]
        b = box2d_from_optical(np.column_stack([co[:, 1], -co[:, 2], co[:, 0]]), K, w, h)
        vis = b is not None and _visible(b, np.hypot(a["ext"][0], a["ext"][1]), depth, seg)
        out.append({"id": a["id"], "cls": a["cls"], "xy": xy, "r": r, "box": b, "vis": bool(vis),
                    "ext": a["ext"], "c": a["c"], "yaw_rel": math.radians(a["yaw_deg"]) - yaw})
    return out


def _visible(box, half_diag, depth, seg) -> bool:
    """Enough object-tagged pixels at about the truth depth inside the box (not hidden behind others)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    s, d = seg[y0:y1 + 1, x0:x1 + 1], depth[y0:y1 + 1, x0:x1 + 1]
    obj = np.isin(s, OBJ_TAGS)
    if not obj.any():
        return False
    zc = np.median(d[obj])
    n = int((obj & (np.abs(d - zc) <= half_diag + 0.5)).sum())
    return n >= max(40, 0.1 * s.size)


def fit_frame_depth(disp, seg, K):
    """Per-frame affine fit of the disparity to the flat-ground range on road pixels 4-20 m ahead.

    Returns (metric depth map, n fit pixels) or (None, n) when the road patch is too small."""
    h, w = disp.shape
    z = ground_zdepth(np.arange(h, dtype=float)[:, None] * np.ones((1, w)), K)
    m = np.isin(seg, ROAD_TAGS) & (z >= 4.0) & (z <= 20.0)
    if m.sum() < 300:
        return None, int(m.sum())
    a, b = fit_inverse_depth(disp[m], z[m])
    return (disp_to_depth(disp, a, b) if a > 0 else None), int(m.sum())


def lift_xy(box, depth, K, pose, cls, shift: bool):
    from adas.perception.ai_detector import _CLASS_DIMS
    from adas.perception.lift import box_to_3d
    p = box_to_3d(box, depth, None, K, pose)
    if p is None:
        return None
    x, y = p[0], p[1]
    if shift:                                  # push the near-surface fix to the centre by half the nominal length
        d = math.hypot(x - pose.cam_x, y)
        k = 0.5 * _CLASS_DIMS[cls][1] / max(d, 1e-6)
        x, y = x + (x - pose.cam_x) * k, y + y * k
    return x, y, p[2], p[3]


# ---------------------------------------------------------------- per-session measurement
OBJECT_CLASSES = ("car", "truck", "cyclist", "pedestrian")
VARIANTS = ("raw", "centre")          # raw box_to_3d fix; centre = + half the nominal class length
CORRIDOR = (2.0, 25.0, -1.0, 1.0)     # ego corridor [x0, x1, y0, y1] m
WARMUP_FRAMES = 3                     # occupancy frames skipped at the start of a session
HORIZON_S = 3.0
ASSOC_M = 3.0


def _infer_frame(models, rgb, cache):
    from adas.perception.ai_detector import ObjClass
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return z["dets"], z["disp"].astype(np.float32)
    dets = np.array([(*d.box_px, d.conf, list(ObjClass).index(d.cls)) for d in models.detect(rgb)
                     if d.cls.value in OBJECT_CLASSES], float).reshape(-1, 6)
    disp = models.disparity(rgb)
    if cache:
        np.savez_compressed(cache, dets=dets, disp=disp.astype(np.float16))
    return dets, disp


def _lane_eval(rgb, meta, t):
    """(mean abs boundary error at 30 m or None, detected?) of the ego lane against the map."""
    from adas.perception.lane_cam import LaneCamConfig, detect_lane
    est = detect_lane(rgb, t, replace(LaneCamConfig(), cam_x=CAM_X, cam_z=CAM_Z, pitch=0.0))
    if est is None:
        return None, False
    ego, ln = meta["ego"], meta["lanes"]["ego"]
    if ln.get("branch"):
        return None, True
    o, yaw = (ego["x"], ego["y"]), math.radians(ego["yaw_deg"])
    tl, tr = (boundary_y_at(world_to_ego(ln[s], o, yaw), 30.0) for s in ("left", "right"))
    if not (np.isfinite(tl) and np.isfinite(tr)):
        return None, True
    return lane_error(lane_boundaries_at(est.e_y, est.e_psi, est.kappa, est.width, 30.0), (tl, tr)), True


def _occ_step(grid, depth, K, pose, prev, ego, truth):
    from adas.perception.geom_frame import geom_step
    from adas.perception.occupancy import new_grid
    if grid is None:
        grid, mv = new_grid(), (0.0, 0.0, 0.0)
    else:
        d = world_to_ego([ego[:2]], prev[:2], prev[2])[0]
        mv = (float(d[0]), float(d[1]), ego[2] - prev[2])
    z = np.where(depth <= 80.0, depth, np.nan)
    grid, _, _ = geom_step(grid, z, K, pose, mv, [])
    boxes = [(t["xy"][0], t["xy"][1], 2 * t["ext"][0], 2 * t["ext"][1], t["yaw_rel"]) for t in truth]
    return grid, false_free_counts(grid, rasterize_boxes(grid.cfg, boxes), CORRIDOR)


def measure_session(sdir, models, acc, cache_dir=None):
    """Run every frame of one session; fill acc (dict of lists); return per-frame info for tracking."""
    from adas.perception.ai_detector import ObjClass
    from adas.perception.lift import CamPose, intrinsics
    pose, info, grid, prev = CamPose(CAM_X, CAM_Z, 0.0), [], None, None
    for k, path in enumerate(sorted(glob.glob(os.path.join(sdir, "[0-9]*.npz")))):
        rgb, depth_t, seg, meta = load_frame(path)
        h, w = depth_t.shape
        K = intrinsics(w, h, FOV)
        cache = os.path.join(cache_dir, os.path.basename(sdir) + "_" + os.path.basename(path)) if cache_dir else None
        dets, disp = _infer_frame(models, rgb, cache)
        depth, nfit = fit_frame_depth(disp, seg, K)
        truth = truth_objects(meta, K, w, h, depth_t, seg)
        ego = (meta["ego"]["x"], meta["ego"]["y"], math.radians(meta["ego"]["yaw_deg"]))
        row = {"session": os.path.basename(sdir), "frame": meta["frame"], "fit_px": nfit, "depth_ok": depth is not None}
        if depth is not None:
            m = (depth_t > 0) & (depth_t <= 50.0)
            row["absrel"] = float(np.mean(np.abs(depth[m] - depth_t[m]) / depth_t[m])) if m.any() else float("nan")
            grid, (ff, nt) = _occ_step(grid, depth, K, pose, prev, ego, truth)
            prev = ego
            if k >= WARMUP_FRAMES:
                acc["ff"].append((ff, nt))
        err, found = _lane_eval(rgb, meta, meta["t"])
        row.update(lane_found=found, lane_err=err)
        boxes = [tuple(d[:4]) for d in dets]
        vis40 = [t for t in truth if t["vis"] and t["r"] <= 40.0]
        hits, n = recall_2d(boxes, [t["box"] for t in vis40])
        row.update(hits40=hits, n40=n)
        acc["frames"].append(row)
        lifted = _match_and_lift(dets, boxes, truth, depth, K, pose, meta, acc, ego, ObjClass)
        info.append({"t": meta["t"], "ego": ego, "lifted": lifted,
                     "actors": {a["id"]: (a["c"][0], a["c"][1], a["cls"]) for a in meta["actors"]
                                if a["id"] != meta["ego"]["id"]}})
    return info


def _match_and_lift(dets, boxes, truth, depth, K, pose, meta, acc, ego, ObjClass):
    """P2 position errors of matched detections; returns per-det lifted world fixes for tracking."""
    if depth is None:
        return []
    pairs = {i: j for i, j in match_2d(boxes, [t["box"] if t["vis"] else (-9, -9, -8, -8) for t in truth])}
    lifted = []
    for i, d in enumerate(dets):
        cls = list(ObjClass)[int(d[5])]
        fix = {v: lift_xy(d[:4], depth, K, pose, cls, v == "centre") for v in VARIANTS}
        if fix["raw"] is None:
            continue
        if i in pairs:
            t = truth[pairs[i]]
            for v in VARIANTS:
                acc["pos"].append((v, t["r"], fix[v][0] - t["xy"][0], fix[v][1] - t["xy"][1]))
        lifted.append((cls, float(d[4]), {v: (*ego_to_world([fix[v][:2]], ego[:2], ego[2])[0], fix[v][2], fix[v][3])
                                          for v in VARIANTS}))
    return lifted


def track_session(info, lanes, variant, acc):
    """IMM tracking on the lifted fixes, then ID switches and 3 s prediction ADE/FDE (vehicles)."""
    from adas.perception.ai_detector import PerceivedObj3D
    from adas.perception.imm import ImmState, confirmed_tracks, imm_step
    from adas.prediction.predict import predict
    state, assigns, dist = ImmState(), [], 0.0
    dt = float(np.median(np.diff([f["t"] for f in info]))) if len(info) > 1 else 0.2
    n_ahead = int(round(HORIZON_S / dt))
    for k, f in enumerate(info):
        dets = [PerceivedObj3D(c, p[variant][0], p[variant][1], p[variant][2], p[variant][3], p[variant][3], conf)
                for c, conf, p in f["lifted"]]
        state = imm_step(state, dets, dt)
        if k:
            dist += math.hypot(f["ego"][0] - info[k - 1]["ego"][0], f["ego"][1] - info[k - 1]["ego"][1])
        tracks = confirmed_tracks(state)
        pairs = _assign(tracks, f["actors"])
        assigns.append({g: tr.track_id for tr, g in pairs})
        for tr, g in pairs:
            fut = [info[k + s]["actors"].get(g) for s in range(1, n_ahead + 1) if k + s < len(info)]
            if f["actors"][g][2] != "vehicle" or len(fut) < n_ahead or any(x is None for x in fut):
                continue
            near = [ln for ln in lanes if np.min(np.hypot(ln[:, 0] - tr.x, ln[:, 1] - tr.y)) < 30.0]
            modes = predict(tr, near, horizon=HORIZON_S, dt=dt)
            best = max(modes, key=lambda m: m.prob)
            e = np.hypot(*(best.xy - np.array([x[:2] for x in fut])).T)
            acc["pred"].append((variant, float(e.mean()), float(e[-1])))
    acc["route"].append((variant, dist, assigns))


def _assign(tracks, actors):
    cand = sorted((math.hypot(tr.x - a[0], tr.y - a[1]), i, g) for i, tr in enumerate(tracks)
                  for g, a in actors.items())
    used_t, used_g, out = set(), set(), []
    for d, i, g in cand:
        if d <= ASSOC_M and i not in used_t and g not in used_g:
            used_t.add(i), used_g.add(g), out.append((tracks[i], g))
    return out


def summarise(acc, latency) -> list[dict]:
    """Table rows: phase, metric, value, exit, verdict, n, note."""
    from adas.prediction.predict import id_switches
    fr = acc["frames"]
    hits, n = sum(r["hits40"] for r in fr), sum(r["n40"] for r in fr)
    ar = [r["absrel"] for r in fr if np.isfinite(r.get("absrel", np.nan))]
    ln = [r["lane_err"] for r in fr if r["lane_err"] is not None]
    ff, nt = sum(a for a, _ in acc["ff"]), sum(b for _, b in acc["ff"])
    R = []

    def add(ph, name, val, ex, hb=True, strict=False, note="", n_=""):
        v = verdict(val, ex, hb, strict) if ex is not None else "-"
        R.append({"phase": ph, "metric": name, "value": val, "exit": ex, "verdict": v, "n": n_, "note": note})
    add("P1", "detection recall <=40 m (yolo, 2D IoU>=0.3, visible truth)", hits / n if n else float("nan"), 0.8, n_=f"{hits}/{n}")
    add("P1", "depth AbsRel <=50 m (DA-V2-S + per-frame ground fit) [oracle-segmentation assisted]", float(np.mean(ar)) if ar else float("nan"), 0.15, False, n_=len(ar),
        note=f"road pixels from CARLA truth segmentation; {sum(1 for r in fr if not r['depth_ok'])} frames had no usable road patch")
    for k in ("yolo_ms", "depth_ms"):
        a = latency.get(k, [])
        add("P1", f"latency {k} p50 / p99 (CARLA Low running)", pctl(a, 50), None, n_=len(a), note=f"p99 {pctl(a, 99):.2f}")
    for lo, hi, nm, ex in ((15, 25, "20 m", 0.5), (40, 60, "50 m", 1.5)):
        for v in VARIANTS:
            e = [(x, y) for vv, r, x, y in acc["pos"] if vv == v and lo <= r <= hi]
            add("P2", f"object BEV RMSE at {nm} [{v}]", bev_rmse(e), ex, False, n_=len(e),
                note=f"median radial error {float(np.median(np.hypot(*np.array(e).T))) if e else float('nan'):.2f} m")
    add("P2", "lane lateral error at 30 m, ego lane (mean abs)", float(np.mean(ln)) if ln else float("nan"), 0.15, False, n_=len(ln),
        note=f"lane_cam found a lane in {sum(r['lane_found'] for r in fr)}/{len(fr)} frames; p95 {pctl(ln, 95):.3f}")
    add("P2", "lane lateral error at 30 m, adjacent lanes", float("nan"), 0.15, False,
        note="NOT-IMPLEMENTED: lane_cam fits the ego lane only; no adjacent-boundary producer")
    add("P2", "stop-line distance error at 20 m", float("nan"), 1.0, False,
        note="NOT-IMPLEMENTED: no stop-line detector (lane_cam ridge filter not turned 90 deg yet)")
    add("P2", "occupancy false-free rate, ego corridor (%) [oracle-segmentation assisted]", 100.0 * ff / nt if nt else float("nan"), 1.0, False, True, n_=f"{ff}/{nt} cells",
        note="truth = actor footprints only (no static objects); odometry from truth")
    for v in VARIANTS:
        p = [(a, f) for vv, a, f in acc["pred"] if vv == v]
        add("P3", f"prediction ADE 3 s vehicles [{v}]", float(np.mean([a for a, _ in p])) if p else float("nan"), 1.0, False, n_=len(p))
        add("P3", f"prediction FDE 3 s vehicles [{v}]", float(np.mean([f for _, f in p])) if p else float("nan"), 2.5, False, n_=len(p))
        rt = [(d, a) for vv, d, a in acc["route"] if vv == v]
        sw = sum(id_switches(a, max(d, 1e-9)) * d / 100.0 for d, a in rt)
        add("P3", f"ID switches per 100 m [{v}]", 100.0 * sw / max(sum(d for d, _ in rt), 1e-9), 1.0, False, True,
            n_=f"{sw:.0f} switches / {sum(d for d, _ in rt):.0f} m")
    return R


def _read_latency(root):
    lat = {"yolo_ms": [], "depth_ms": []}
    for p in glob.glob(os.path.join(root, "*", "latency.csv")):
        for r in csv.DictReader(open(p)):
            for k in lat:
                lat[k].append(float(r[k]))
    return lat


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(root, out, yolo, cache=True):
    os.makedirs(out, exist_ok=True)
    models = Models(yolo)
    acc = {"frames": [], "pos": [], "ff": [], "pred": [], "route": []}
    cdir = os.path.join(out, "infer_cache") if cache else None
    if cdir:
        os.makedirs(cdir, exist_ok=True)
    for sdir in sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)):
        lanes = [np.array(p, float) for p in json.load(open(os.path.join(sdir, "lanes_map.json")))]
        info = measure_session(sdir, models, acc, cdir)
        for v in VARIANTS:
            track_session(info, lanes, v, acc)
    rows = summarise(acc, _read_latency(root))
    _write_csv(os.path.join(out, "summary.csv"), rows)
    _write_csv(os.path.join(out, "per_frame.csv"), acc["frames"])
    _write_csv(os.path.join(out, "bev_pos_errors.csv"),
               [{"variant": v, "range_m": r, "ex": x, "ey": y} for v, r, x, y in acc["pos"]])
    for r in rows:
        print(f"{r['phase']} {r['metric']}: {r['value']:.4g} exit {r['exit']} -> {r['verdict']} {r['n']} {r['note']}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m adas.eval.perception_acc")
    ap.add_argument("--frames", required=True, help="collect_truth output root (one dir per session)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--yolo", required=True, help="yolo26n .engine or .pt")
    a = ap.parse_args(argv)
    run(a.frames, a.out, a.yolo)


if __name__ == "__main__":
    main()
