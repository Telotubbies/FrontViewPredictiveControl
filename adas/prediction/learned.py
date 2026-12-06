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


class LatticePredictor:
    """`StackConfig.pred_fn`: learned multi-modal obstacles for the lattice, in the path frame (s, l).

    Histories are kept per track id in the path frame and converted to the world frame with the route polyline;
    the route lane and its +-3.5 m neighbours are the HD-map lane inputs. Short histories are back-filled with
    constant velocity. Returns Obstacles whose modes are the K predicted trajectories."""

    def __init__(self, path, predictor: LearnedPredictor, horizon: float = 4.0) -> None:
        self.path, self.pred, self.horizon = path, predictor, horizon
        self._hist: dict = {}
        self._last = None
        self._n = 0

    def _world(self, s: float, l: float):
        p = self.path.point_at(min(max(s, 0.0), self.path.length))
        return np.array([p.x - l * math.sin(p.psi), p.y + l * math.cos(p.psi)]), p.psi

    def __call__(self, actors):
        from adas.core.types import ObjectKind
        from adas.planning.lattice import Obstacle, ObsMode
        if actors is not self._last:
            self._last = actors
            self._n += 1
            for a in actors:
                if self._n % 2 == 0:            # the stack ticks at 20 Hz, the predictor history is 10 Hz
                    self._hist.setdefault(a.track_id, []).append((a.s_rear + 0.5 * a.length, a.l))
                    self._hist[a.track_id] = self._hist[a.track_id][-H:]
        out = []
        for a in actors:
            sc = a.s_rear + 0.5 * a.length
            h = list(self._hist.get(a.track_id, []))
            if not h or abs(h[-1][0] - sc) > 3.0:
                h = [(sc, a.l)]
            while len(h) < H:                                 # back-fill with constant velocity
                s0, l0 = h[0]
                h.insert(0, (s0 - a.v * DT, l0 - a.v_l * DT))
            xy = np.array([self._world(s_, l_)[0] for s_, l_ in h[-H:]])
            w_now, psi = self._world(sc, a.l)
            yaw = math.atan2(xy[-1, 1] - xy[-3, 1], xy[-1, 0] - xy[-3, 0]) if math.hypot(a.v, a.v_l) > 0.5 else psi
            lanes = []
            for off in (0.0, 3.5, -3.5):
                ss = np.arange(sc - 30.0, sc + 90.0, 2.0)
                lanes.append(np.array([self._world(q, off)[0] for q in ss]))
            kind = 1 if a.kind is ObjectKind.PEDESTRIAN else 0
            pr, traj = self.pred.predict_xy(xy, yaw, lanes, kind)
            t = np.concatenate([[0.0], DT * np.arange(1, T + 1)])
            modes = []
            for k in range(K):
                sl = [self.path.project(float(x), float(y), psi, sc) for x, y in traj[k][:: 1]]
                s_ = np.concatenate([[sc], [f.s for f in sl]])
                l_ = np.concatenate([[a.l], [f.e_y for f in sl]])
                modes.append(ObsMode(t, s_, l_, 0.5 * a.length, 0.5 * a.width))
            out.append(Obstacle(tuple(modes)))
        return out
