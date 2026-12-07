"""Tests for the Frenet localization EKF ([SIM-SURROGATE]).

Truth is simulated here in Frenet coordinates; adas.sim is not imported.
"""
import math
from dataclasses import FrozenInstanceError, fields

import numpy as np
import pytest

from adas.core.mathutil import wrap_angle
from adas.localization.frenet_ekf import (
    Landmark,
    LandmarkObs,
    LaneObs,
    LocConfig,
    LocInputs,
    LocMemory,
    loc_init,
    loc_step,
)


class StraightMap:
    __slots__ = ()

    def kappa_at(self, s: float) -> float:
        return 0.0


class ConstCurvMap:
    __slots__ = ("k",)

    def __init__(self, k: float) -> None:
        self.k = k

    def kappa_at(self, s: float) -> float:
        return self.k


def _straight_landmark_run(seed: int, use_landmarks: bool, t_end: float = 60.0,
                           dt: float = 0.1, v_m: float = 15.0,
                           kv_true: float = 0.02):
    """Constant-speed straight run; returns truth/estimate history and landmark NIS."""
    cfg = LocConfig()
    rng = np.random.default_rng(seed)
    v_true = v_m * (1.0 - kv_true)
    lms = tuple(Landmark(2 * i + j, 50.0 * i, lat)
                for i in range(1, 40) for j, lat in enumerate((5.0, -5.0)))
    mem = loc_init(0.0, 0.0, cfg=cfg)
    _, _, mem = loc_step(LocInputs(t=0.0, v_m=v_m, r_m=0.0), mem, StraightMap(), lms, cfg)
    hist, nis = [], []
    n = int(round(t_end / dt))
    for k in range(1, n + 1):
        t = dt * k
        s_true = v_true * t
        lane = LaneObs(rng.normal(0.0, cfg.sigma_ey_meas),
                       rng.normal(0.0, cfg.sigma_epsi_meas), t)
        obs = []
        if use_landmarks:
            for lm in lms:
                dx = lm.s - s_true
                if not 0.0 < dx <= cfg.lm_range_max:
                    continue
                dy = lm.l - 0.0
                obs.append(LandmarkObs(
                    math.hypot(dx, dy) + rng.normal(0.0, cfg.sigma_rho),
                    wrap_angle(math.atan2(dy, dx) + rng.normal(0.0, cfg.sigma_beta)),
                    t))
        inp = LocInputs(t=t, v_m=v_m, r_m=0.0, lane=lane, landmarks=tuple(obs))
        est, updates, mem = loc_step(inp, mem, StraightMap(), lms, cfg)
        for u in updates:
            if u.kind == "landmark" and u.accepted:
                nis.append(u.nis)
        hist.append((t, s_true, est.s, est.k_v, est.var_s))
    return hist, nis


def test_straight_road_station_advances_exactly():
    cfg = LocConfig()
    track = StraightMap()
    mem = loc_init(0.0, 0.0, cfg=cfg)
    est, updates, mem = loc_step(LocInputs(t=0.0, v_m=10.0, r_m=0.0), mem, track, (), cfg)
    for k in range(1, 101):
        t = 0.1 * k
        inp = LocInputs(t=t, v_m=10.0, r_m=0.0)
        est, updates, mem = loc_step(inp, mem, track, (), cfg)
        assert est.s == pytest.approx(10.0 * t, abs=1e-6)
        assert est.e_y == pytest.approx(0.0, abs=1e-9)
        assert est.e_psi == pytest.approx(0.0, abs=1e-9)
        assert updates == ()


def test_constant_curvature_keeps_lane_centre_and_heading():
    cfg = LocConfig()
    track = ConstCurvMap(0.01)
    mem = loc_init(0.0, 0.0, cfg=cfg)
    v = 12.0
    _, _, mem = loc_step(LocInputs(t=0.0, v_m=v, r_m=v * 0.01), mem, track, (), cfg)
    for k in range(1, 101):
        t = 0.1 * k
        lane = LaneObs(e_y=0.0, e_psi=0.0, t_meas=t)
        inp = LocInputs(t=t, v_m=v, r_m=v * 0.01, lane=lane)
        est, updates, mem = loc_step(inp, mem, track, (), cfg)
        assert updates[0].accepted
        assert est.e_y == pytest.approx(0.0, abs=1e-6)
        assert est.e_psi == pytest.approx(0.0, abs=1e-6)
        assert est.s == pytest.approx(v * t, abs=1e-6)


def test_accelerating_straight_run_integrates_the_trapezoid_odometry():
    """Each interval uses the mean of its two endpoint odometry samples, not a zero-order
    hold: a linear speed ramp is integrated exactly, while holding v(t - dt) loses
    0.5 a dt^2 per tick (1.0 m after 10 s at a = 2 m/s^2) and left a ~0.1 m station bias
    through an acceleration phase in the closed loop (TASK G, LOC-arc-R100-60)."""
    cfg = LocConfig()
    track = StraightMap()
    mem = loc_init(0.0, 0.0, cfg=cfg)
    _, _, mem = loc_step(LocInputs(t=0.0, v_m=10.0, r_m=0.0), mem, track, (), cfg)
    for k in range(1, 101):
        t = 0.1 * k
        est, _, mem = loc_step(LocInputs(t=t, v_m=10.0 + 2.0 * t, r_m=0.0), mem, track,
                               (), cfg)
        assert est.s == pytest.approx(10.0 * t + t * t, abs=1e-6), f"t={t}"


def test_rear_lateral_speed_enters_the_station_rate():
    """s_dot = (v cos e_psi - v_y_rear sin e_psi) / (1 - kappa e_y).  A rear-axle drift of
    1 m/s with a 0.1 rad heading error moves the station 0.01 m per 0.1 s less than the
    kinematic v_y_rear = 0 model, and the same term sets the lateral rate (TASK G: ignoring
    it left a 0.04 m station under-estimate per 25 s)."""
    cfg = LocConfig()
    mem = loc_init(0.0, 0.0, 0.0, 0.1, cfg=cfg)
    est, _, _ = loc_step(LocInputs(t=0.1, v_m=10.0, r_m=0.0, v_y_rear=1.0),
                         mem, StraightMap(), (), cfg)
    assert est.s == pytest.approx(0.1 * (10.0 * math.cos(0.1) - math.sin(0.1)), abs=1e-12)
    assert est.e_y == pytest.approx(0.1 * (10.0 * math.sin(0.1) + math.cos(0.1)),
                                    abs=1e-12)



def test_lane_only_observes_gyro_bias():
    cfg = LocConfig()
    track = StraightMap()
    mem = loc_init(0.0, 0.0, cfg=cfg)
    v, bias = 15.0, 0.01
    for k in range(1, 201):
        t = 0.1 * k
        lane = LaneObs(e_y=0.0, e_psi=0.0, t_meas=t)
        inp = LocInputs(t=t, v_m=v, r_m=bias, lane=lane)
        est, _, mem = loc_step(inp, mem, track, (), cfg)
    assert abs(est.b_r - bias) < 0.002
    assert abs(est.e_psi) < 1e-3


def test_landmarks_observe_station_and_wheel_scale():
    hist, nis = _straight_landmark_run(seed=7, use_landmarks=True)
    tail = [h for h in hist if h[0] >= 30.0]
    rms = math.sqrt(sum((h[2] - h[1]) ** 2 for h in tail) / len(tail))
    assert rms < 0.3, f"station RMS {rms:.3f} m"
    assert abs(hist[-1][3] - 0.02) < 0.005, f"k_v {hist[-1][3]:.4f}"
    mean_nis = sum(nis) / len(nis)
    assert 1.0 <= mean_nis <= 3.0, f"mean landmark NIS {mean_nis:.3f}"


def test_station_variance_grows_without_landmarks():
    hist, nis = _straight_landmark_run(seed=7, use_landmarks=False)
    assert nis == []
    for (_, _, _, _, prev), (_, _, _, _, cur) in zip(hist, hist[1:]):
        assert cur >= prev - 1e-12, f"P_ss decreased {prev!r} -> {cur!r}"
    assert hist[-1][4] > hist[10][4]


def test_wrong_landmark_is_rejected_by_the_gate():
    cfg = LocConfig()
    true_lm = Landmark(lid=1, s=50.0, l=5.0)
    rho = math.hypot(50.0, 5.0)
    beta = math.atan2(5.0, 50.0)
    obs = LandmarkObs(rho=rho, beta=beta, t_meas=0.1)
    inp = LocInputs(t=0.1, v_m=0.0, r_m=0.0, landmarks=(obs,))
    good_est, good_up, mem = loc_step(inp, loc_init(0.0, 0.0, cfg=cfg), StraightMap(),
                                      (true_lm,), cfg)
    assert good_up[0].accepted and good_up[0].lid == 1
    shifted = Landmark(lid=1, s=70.0, l=5.0)
    _, bad_up, _ = loc_step(inp, mem, StraightMap(), (shifted,), cfg)
    assert not bad_up[0].accepted
    assert bad_up[0].nis > cfg.gate


def test_delayed_lane_measurement_matches_on_time_epoch():
    cfg = LocConfig()
    tick, v, r = 0.05, 10.0, 0.01
    z_ey, z_epsi = 0.5, 0.02
    mem_a = loc_init(0.0, 0.0, cfg=cfg)
    mem_b = loc_init(0.0, 0.0, cfg=cfg)
    for k in range(1, 7):
        t = tick * k
        lane_a = LaneObs(z_ey, z_epsi, t_meas=t - tick) if k == 4 else None
        lane_b = LaneObs(z_ey, z_epsi, t_meas=t) if k == 3 else None
        est_a, up_a, mem_a = loc_step(
            LocInputs(t=t, v_m=v, r_m=r, lane=lane_a), mem_a, StraightMap(), (), cfg)
        est_b, up_b, mem_b = loc_step(
            LocInputs(t=t, v_m=v, r_m=r, lane=lane_b), mem_b, StraightMap(), (), cfg)
        assert [u.accepted for u in up_a] == ([True] if k == 4 else [])
        assert [u.accepted for u in up_b] == ([True] if k == 3 else [])
        if k >= 4:
            assert est_a.s == pytest.approx(est_b.s, abs=1e-9)
            assert est_a.e_y == pytest.approx(est_b.e_y, abs=1e-9)
            assert est_a.e_psi == pytest.approx(est_b.e_psi, abs=1e-9)
            assert est_a.var_ey == pytest.approx(est_b.var_ey, rel=1e-9)
            assert mem_a.x == pytest.approx(mem_b.x, abs=1e-9)
    assert est_a.e_y > 0.1


def test_inputs_and_memory_are_immutable():
    cfg = LocConfig()
    lms = (Landmark(lid=3, s=40.0, l=5.0),)
    inp = LocInputs(t=0.1, v_m=10.0, r_m=0.0,
                    lane=LaneObs(0.01, 0.001, 0.1),
                    landmarks=(LandmarkObs(40.3, 0.12, 0.1),))
    snapshot = inp
    mem = loc_init(0.0, 0.0, cfg=cfg)
    _, _, new_mem = loc_step(inp, mem, StraightMap(), lms, cfg)
    assert inp == snapshot
    assert inp.landmarks == snapshot.landmarks
    assert isinstance(new_mem, LocMemory)
    assert [f.name for f in fields(LocMemory)] == [
        "t", "x", "P", "last", "buffer", "t_last_update"]
    with pytest.raises(FrozenInstanceError):
        inp.v_m = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        new_mem.t = 1.0  # type: ignore[misc]
    assert new_mem.last is inp
