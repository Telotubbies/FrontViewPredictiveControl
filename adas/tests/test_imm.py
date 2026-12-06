"""IMM tracker tests: turning car, crossing targets, coasting, clutter."""
from __future__ import annotations

import math

import numpy as np

from adas.perception.ai_detector import ObjClass, PerceivedObj3D
from adas.perception.imm import (ImmConfig, ImmState, cv_f_q, confirmed_tracks, imm_step, kf_update)

DT = 0.05
CFG = ImmConfig()


def det(x, y, cls=ObjClass.CAR):
    return PerceivedObj3D(cls, float(x), float(y), 0.0, 1.9, 4.5, 0.9)


def turning_truth(n, v=10.0, w=0.4):
    t = np.arange(n) * DT
    yaw = w * t
    return np.stack([v / w * np.sin(yaw), v / w * (1 - np.cos(yaw))], 1)


def test_turning_car_ctrv_prob_and_rmse_beat_cv():
    rng = np.random.default_rng(1)
    truth = turning_truth(300)
    meas = truth + rng.normal(0, CFG.sigma_r, truth.shape)
    st, est, mus = ImmState(), [], []
    # pure CV KF baseline with the same CV noise
    F, Q = cv_f_q(DT, CFG.sa_cv)
    xc, Pc = np.array([*meas[0], 0, 0.0]), np.diag([.16, .16, 25, 25.0])
    H, R = np.eye(4)[:2], np.eye(2) * CFG.sigma_r**2
    cv_est = []
    for k in range(300):
        st = imm_step(st, [det(*meas[k])], DT, CFG)
        tr = confirmed_tracks(st)
        est.append((tr[0].x, tr[0].y) if tr else (np.nan, np.nan))
        mus.append(tr[0].p_ctrv if tr else np.nan)
        xc, Pc = F @ xc, F @ Pc @ F.T + Q
        xc, Pc, _ = kf_update(xc, Pc, meas[k], H, R)
        cv_est.append(xc[:2])
    sl = slice(100, 300)
    rm = lambda e: float(np.sqrt(np.mean(np.sum((np.asarray(e)[sl] - truth[sl]) ** 2, 1))))
    assert np.mean(mus[100:]) > 0.7
    assert rm(est) < rm(cv_est)


def test_crossing_targets_no_id_switch():
    rng = np.random.default_rng(2)
    n = 200
    t = np.arange(n) * DT
    a = np.stack([10 * t, np.zeros(n)], 1)            # A drives +x; B crosses its path ~3 m behind A
    b = np.stack([np.full(n, 56.0), -25 + 5 * t], 1)
    st, ids, switches = ImmState(), {}, 0
    for k in range(n):
        ds = [det(*(a[k] + rng.normal(0, .3, 2))), det(*(b[k] + rng.normal(0, .3, 2)))]
        st = imm_step(st, ds, DT, CFG)
        for g, p in (("a", a[k]), ("b", b[k])):
            cands = [(math.hypot(tr.x - p[0], tr.y - p[1]), tr.track_id) for tr in confirmed_tracks(st)]
            if cands and min(cands)[0] < 2.0:
                tid = min(cands)[1]
                switches += g in ids and ids[g] != tid
                ids[g] = tid
    assert switches == 0 and len(set(ids.values())) == 2


def test_coasting_keeps_track_over_3_missed_frames():
    st = ImmState()
    for k in range(20):
        st = imm_step(st, [det(10 + 0.5 * k, 0)], DT, CFG)
    tid = confirmed_tracks(st)[0].track_id
    for _ in range(3):
        st = imm_step(st, [], DT, CFG)
    tr = confirmed_tracks(st)
    assert len(tr) == 1 and tr[0].track_id == tid and tr[0].missed == 3
    st = imm_step(st, [det(10 + 0.5 * 24, 0)], DT, CFG)
    assert confirmed_tracks(st)[0].track_id == tid and confirmed_tracks(st)[0].missed == 0
    for _ in range(CFG.max_coast + 1):
        st = imm_step(st, [], DT, CFG)
    assert confirmed_tracks(st) == ()


def test_clutter_creates_no_confirmed_tracks():
    rng = np.random.default_rng(3)
    st = ImmState()
    for _ in range(300):
        ds = [det(*rng.uniform([0, -20], [80, 20])) for _ in range(rng.integers(0, 4))]
        st = imm_step(st, ds, DT, CFG)
        assert confirmed_tracks(st) == ()
