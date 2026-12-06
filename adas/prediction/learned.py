"""Learned multi-modal trajectory predictor (MTR-lite: history GRU + HD-map lane encoder + K modes) [SIM-CARLA].

Input in the agent frame (x forward along its heading, y right, origin = current position):
  history  (H, 5): x, y, cos(dpsi), sin(dpsi) w.r.t. the current heading is not observed from tracks, so the
                   features are x, y, vx, vy (agent frame) and speed, for the last H steps at 0.1 s
  lanes    (L, P, 2): up to L=4 nearest HD-map centre-line polylines, P=20 points (ahead 0..60 m), agent frame
  kind     0 vehicle / 1 pedestrian
Output: K=3 modes x T=40 steps (4 s at 0.1 s) of (x, y) in the agent frame + mode logits.
Trained by adas/train/trajectory.py on CARLA NPC tracks (winner-takes-all regression + mode CE), no RL.
"""
from __future__ import annotations

import math

import numpy as np

H, T, K, L, P = 20, 40, 3, 4, 20
DT = 0.1


def _torch():
    import torch
    return torch


def build_net():
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self, d=96) -> None:
            super().__init__()
            self.hist = nn.GRU(5, d, batch_first=True)
            self.lane_pt = nn.Sequential(nn.Linear(2, d), nn.ReLU(), nn.Linear(d, d))
            self.lane_ctx = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU())
            self.kind = nn.Embedding(2, d)
            self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
            self.trunk = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.ReLU(), nn.Linear(2 * d, 2 * d), nn.ReLU())
            self.traj = nn.Linear(2 * d, K * T * 2)
            self.logit = nn.Linear(2 * d, K)

        def forward(self, hist, lanes, kind):
            b = hist.shape[0]
            _, h = self.hist(hist)
            h = h[0] + self.kind(kind)
            pts = self.lane_pt(lanes.reshape(b, L * P, 2)).reshape(b, L, P, -1)
            lane = self.lane_ctx(torch.cat([pts.max(2)[0], pts.mean(2)], dim=-1))     # (b, L, d)
            ctx, _ = self.attn(h[:, None], lane, lane)
            z = self.trunk(torch.cat([h, ctx[:, 0], lane.max(1)[0]], dim=-1))
            traj = self.traj(z).reshape(b, K, T, 2)
            # residual to constant velocity: easy start, the net learns the deviation
            v = hist[:, -1, 2:4]
            cv = v[:, None, None, :] * (DT * torch.arange(1, T + 1, device=hist.device))[None, None, :, None]
            return traj + cv, self.logit(z)

    return Net()


def agent_frame(x: float, y: float, yaw: float):
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, s], [-s, c]])        # world -> agent (x forward, y right, same handedness as the stack)
    return R, np.array([x, y])


def encode(hist_xy: np.ndarray, yaw: float, lanes_world, kind: int):
    """hist_xy (H, 2) world positions at 0.1 s (last = now); returns the three network inputs (numpy)."""
    R, o = agent_frame(hist_xy[-1, 0], hist_xy[-1, 1], yaw)
    rel = (hist_xy - o) @ R.T
    vel = np.vstack([np.zeros((1, 2)), np.diff(rel, axis=0) / DT])
    vel[0] = vel[1] if len(vel) > 1 else 0.0
    # the velocities of the history are given in the CURRENT agent frame
    h = np.concatenate([rel, vel, np.hypot(vel[:, 0:1], vel[:, 1:2])], axis=1).astype(np.float32)
    lane_arr = np.zeros((L, P, 2), np.float32)
    cand = []
    for ln in lanes_world:
        ln = np.asarray(ln, float)
        if len(ln) < 2:
            continue
        loc = (ln - o) @ R.T
        d = np.hypot(loc[:, 0], loc[:, 1])
        i = int(np.argmin(d))
        cand.append((float(d[i]), i, loc))
    cand.sort(key=lambda c: c[0])
    for j, (_d, i, loc) in enumerate(cand[:L]):
        seg = loc[i:]
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))]) if len(seg) > 1 else np.zeros(1)
        s = np.linspace(0.0, 60.0, P)
        lane_arr[j, :, 0] = np.interp(s, cum, seg[:, 0]) if len(seg) > 1 else seg[0, 0]
        lane_arr[j, :, 1] = np.interp(s, cum, seg[:, 1]) if len(seg) > 1 else seg[0, 1]
    return h, lane_arr, kind, R, o


class LearnedPredictor:
    """Drop-in for `adas.prediction.predict.predict` (returns Modes in world coordinates)."""

    def __init__(self, weights: str, device: str = "cuda") -> None:
        torch = _torch()
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.net = build_net().to(self.dev).eval()
        self.net.load_state_dict(torch.load(weights, map_location=self.dev, weights_only=True))

    def predict_xy(self, hist_xy: np.ndarray, yaw: float, lanes_world, kind: int):
        torch = _torch()
        h, la, k, R, o = encode(hist_xy, yaw, lanes_world, kind)
        with torch.no_grad():
            tr, lg = self.net(torch.from_numpy(h)[None].to(self.dev), torch.from_numpy(la)[None].to(self.dev),
                              torch.tensor([k], device=self.dev))
        pr = torch.softmax(lg[0], 0).cpu().numpy()
        traj = tr[0].cpu().numpy()                      # (K, T, 2) agent frame
        return pr, np.einsum("ij,ktj->kti", R.T, traj) + o       # back to the world frame
