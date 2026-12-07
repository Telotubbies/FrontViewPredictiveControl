"""M5: speed planner, PI+FF speed control, ACC (CTH, string stability, Stop&Go), target selection."""
import dataclasses
import math

import numpy as np
import pytest

from adas.control.common import make_lateral_input
from adas.control.longitudinal import (SpeedCtlConfig, SpeedCtlMemory, kinematic_to_command,
                                       speed_step)
from adas.control.lqr import LqrConfig, lqr_step
from adas.core.types import ActuatorCmd, ObjectKind, ObjectTrack, VehicleParams
from adas.features.acc import AccConfig, AccMemory, AccMode, acc_step
from adas.features.speed_planner import (V_CAMERA_ONLY, SpeedPlannerConfig, SpeedRef, curve_speed_cap,
                                         curve_speed_envelope, speed_ref_step, target_speed)
from adas.features.target_selection import (TargetConfig, TargetMemory, in_path,
                                            select_acc_target)
from adas.road import tracks
from adas.sim.lateral_harness import initial_state_on_path
from adas.sim.longitudinal_harness import LonObs, run_longitudinal
from adas.vehicle.plant import plant_step

P = VehicleParams()
DT = 0.05


# ---------- speed control ----------
@pytest.mark.parametrize("use_ff", [True, False])
@pytest.mark.parametrize("v_set", [5.0, 15.0, 30.0])
def test_speed_pi_steady_state_error_with_drag(use_ff, v_set):
    cfg = SpeedCtlConfig(use_resistance_ff=use_ff)
    mem = {"m": SpeedCtlMemory()}

    def policy(obs: LonObs) -> float:
        cmd, mem["m"] = speed_step(v_set, 0.0, obs.v_ego, DT, mem["m"], P, cfg)
        return cmd.accel

    tr = run_longitudinal(policy, P, v0=0.0, t_end=60.0)
    assert abs(tr.v[-1] - v_set) < 0.1
    assert np.max(tr.v) < v_set + 1.0                      # bounded overshoot


def test_speed_pi_robust_to_resistance_model_error():
    """Plant drag +50 %, rolling x2 vs the controller's model: the integral must absorb it."""
    plant = dataclasses.replace(P, drag_coeff=1.5 * P.drag_coeff, rolling_accel=2 * P.rolling_accel)
    mem = {"m": SpeedCtlMemory()}

    def policy(obs):
        cmd, mem["m"] = speed_step(25.0, 0.0, obs.v_ego, DT, mem["m"], P, SpeedCtlConfig())
        return cmd.accel

    tr = run_longitudinal(policy, plant, v0=20.0, t_end=60.0)
    assert abs(tr.v[-1] - 25.0) < 0.1


def test_standstill_hold_does_not_wind_up():
    mem = SpeedCtlMemory(integral=0.8)
    for _ in range(100):
        cmd, mem = speed_step(0.0, 0.0, 0.0, DT, mem, P, SpeedCtlConfig())
    assert cmd.accel <= -0.5 and mem.integral == 0.0


# ---------- speed planner ----------
def test_target_speed_rules():
    assert target_speed(30.0, 22.2, 15.0) == 15.0
    assert target_speed(30.0, None, None) == V_CAMERA_ONLY   # H6 cap
    assert target_speed(10.0, None, None) == 10.0


def test_curve_cap_formula_on_arc_and_braking_envelope():
    cfg = SpeedPlannerConfig()
    arc = tracks.arc(radius=50.0, angle=math.pi / 2, lead_in=200.0, lead_out=50.0)
    a_y = cfg.a_y_max
    assert curve_speed_cap(arc, 220.0, 11.0, cfg) == pytest.approx(math.sqrt(a_y * 50.0), rel=1e-6)
    v = 25.0
    far = curve_speed_cap(arc, 100.0, v, cfg)           # 100 m before the arc
    a_plan = cfg.a_plan_ratio * cfg.a_dec
    d_lead = v * a_plan / cfg.j_max                     # jerk lead (M8)
    assert far == pytest.approx(math.sqrt(a_y * 50.0 + 2 * a_plan * (100.0 - d_lead)), rel=1e-3)


def test_curve_speed_respects_lateral_accel_closed_loop():
    """Plant + LQR lateral + planner + speed PI on R=50 m: a_y = v^2 |kappa| <= a_y_max (+5 %)."""
    cfg = SpeedPlannerConfig()
    path = tracks.arc(radius=50.0, angle=math.pi / 2, lead_in=250.0, lead_out=60.0)
    s = initial_state_on_path(path, P, 1.0, 0.0, 25.0)
    ref, smem, s_hint = SpeedRef(25.0, 0.0, 25.0), SpeedCtlMemory(), None
    a_y, jerk, a_prev = [], [], 0.0
    for _ in range(int(40.0 / DT)):
        inp = make_lateral_input(s, path, P, s_hint)
        s_hint = inp.rear.s
        if s_hint > path.length - 5.0:
            break
        cap, a_ff = curve_speed_envelope(path, inp.rear.s, s.v, cfg)
        v_tgt = target_speed(25.0, None, cap)
        ref = speed_ref_step(ref, v_tgt, DT, cfg, a_ff if v_tgt == cap else 0.0)
        jerk.append(abs(ref.a_ref - a_prev) / DT)
        a_prev = ref.a_ref
        lon, smem = speed_step(ref.v_ref, ref.a_ref, s.v, DT, smem, P, SpeedCtlConfig())
        lat = lqr_step(inp, P, LqrConfig())
        if abs(inp.rear.kappa) > 0.0:
            a_y.append(s.v ** 2 * abs(inp.rear.kappa))
        s = plant_step(s, ActuatorCmd(lat.delta, lon.accel), P, DT)
    assert a_y, "never reached the arc"
    assert max(a_y) <= 1.05 * cfg.a_y_max, f"max a_y {max(a_y):.2f}"
    assert max(jerk) <= cfg.j_max + 1e-9


# ---------- ACC ----------
def _G(w, cfg: AccConfig, tau_a: float, delay: float = 0.0):
    """Lead-to-follower speed transfer with an extra pure delay on the ACC command:
    G = (k2 s + k1) e^{-sD} / (tau s^3 + s^2 + ((k2 + k1 tau_h) s + k1) e^{-sD})."""
    s = 1j * w
    e = np.exp(-s * delay)
    return (cfg.k2 * s + cfg.k1) * e / (tau_a * s ** 3 + s ** 2
                                        + ((cfg.k2 + cfg.k1 * cfg.tau_h) * s + cfg.k1) * e)


def test_acc_string_stability_computed():
    cfg, w = AccConfig(), np.logspace(-3, 2, 20000)
    g = np.abs(_G(w, cfg, P.tau_accel))
    assert np.max(g) <= 1.0 + 1e-9
    roots = np.roots([P.tau_accel, 1.0, cfg.k2 + cfg.k1 * cfg.tau_h, cfg.k1])
    assert np.all(roots.real < 0.0)


def test_acc_string_stability_margin_under_delay_is_reported():
    """[SIM-SURROGATE] Find the extra loop delay at which max|G| first exceeds 1 (informational)."""
    cfg, w = AccConfig(), np.logspace(-3, 2, 20000)
    lim = next((d for d in np.arange(0.0, 0.5, 0.01) if np.max(np.abs(_G(w, cfg, P.tau_accel, d))) > 1.0),
               None)
    print(f"ACC string stability lost at extra delay {lim} s")


def _acc_policy(v_set, resume_fn=lambda t: False):
    mem = {"acc": AccMemory(), "spd": SpeedCtlMemory(), "modes": []}

    def policy(obs: LonObs) -> float:
        out, mem["acc"] = acc_step(True, False, obs.gap, obs.v_ego, obs.v_lead, resume_fn(obs.t),
                                   mem["acc"], AccConfig())
        cmd, mem["spd"] = speed_step(v_set, 0.0, obs.v_ego, DT, mem["spd"], P, SpeedCtlConfig())
        mem["modes"].append(out.mode)
        if out.accel is None:
            return cmd.accel
        return min(cmd.accel, kinematic_to_command(out.accel, obs.v_ego, P))

    return policy, mem


def test_acc_gap_converges_to_time_gap_policy():
    cfg = AccConfig()
    policy, mem = _acc_policy(25.0)
    tr = run_longitudinal(policy, P, v0=20.0, t_end=60.0, lead_gap0=80.0, lead_v0=15.0)
    assert not tr.collided
    assert tr.gap[-1] == pytest.approx(cfg.d0 + cfg.tau_h * tr.v[-1], abs=0.5)
    assert tr.v[-1] == pytest.approx(15.0, abs=0.1)
    assert mem["modes"][-1] is AccMode.FOLLOW


def test_acc_stop_and_go():
    cfg = AccConfig()
    resume_t = 25.0
    policy, mem = _acc_policy(15.0, resume_fn=lambda t: t > resume_t)

    def lead_accel(t, v):
        if 5.0 < t < 10.0:
            return -3.0                        # lead brakes to standstill
        if t > 20.0 and v < 10.0:
            return 1.0                         # lead drives off at t=20
        return 0.0

    tr = run_longitudinal(policy, P, v0=15.0, t_end=45.0, lead_gap0=4.0 + 1.8 * 15.0,
                          lead_v0=15.0, lead_accel=lead_accel)
    assert not tr.collided
    assert np.nanmin(tr.gap) > cfg.d0 - 1.0
    modes = mem["modes"]
    assert AccMode.STOP_GO in modes
    i_go = modes.index(AccMode.STOP_GO)
    t = tr.t
    stop_go_until = max(i for i, m in enumerate(modes) if m is AccMode.STOP_GO)
    assert t[stop_go_until] >= resume_t - DT        # held until resume despite lead moving at t=20
    assert modes[-1] is AccMode.FOLLOW and tr.v[-1] > 5.0
    assert np.all(tr.v >= 0.0) and i_go > 0


def test_acc_off_and_cap_modes():
    out, _ = acc_step(False, False, 10.0, 10.0, 5.0, False, AccMemory(), AccConfig())
    assert out.mode is AccMode.OFF and out.accel is None
    out, _ = acc_step(True, True, 10.0, 10.0, 5.0, False, AccMemory(), AccConfig())
    assert out.mode is AccMode.CAP and out.accel is not None and out.accel < 0
    out, _ = acc_step(True, True, 0.5, 0.0, 0.0, True, AccMemory(AccMode.STOP_GO), AccConfig())
    assert out.mode is AccMode.CAP                   # no Stop&Go automation in DEGRADED


# ---------- target selection ----------
def _obj(i, x, y, kind=ObjectKind.VEHICLE):
    return ObjectTrack(track_id=i, x_rel=x, y_rel=y, v_rel_x=0.0, kind=kind)


def test_in_path_corridor_is_path_relative_not_vehicle_frame():
    cfg = TargetConfig()
    k = 1.0 / 200.0                                       # right curve: vehicle-frame path y=+4 m at x=40
    assert in_path(_obj(1, 40.0, 0.0), k, cfg)            # same lane on the curve (y_rel path-relative)
    assert not in_path(_obj(1, 40.0, 4.0), k, cfg)        # 4 m off the path is the next lane
    assert not in_path(_obj(1, 40.0, 0.0, ObjectKind.SIGN), 0.0, cfg)
    assert not in_path(_obj(1, -10.0, 0.0), 0.0, cfg)     # behind


def test_cut_in_requires_persistence_cut_out_is_immediate():
    cfg, mem = TargetConfig(), TargetMemory()
    lead, cutin = _obj(1, 50.0, 0.0), _obj(2, 20.0, 0.5)
    tgt, mem = select_acc_target([lead], 0.0, mem, cfg)
    assert tgt.track_id == 1
    seen = []
    for _ in range(cfg.n_persist):
        tgt, mem = select_acc_target([lead, cutin], 0.0, mem, cfg)
        seen.append(tgt.track_id)
    assert seen[:-1] == [1] * (cfg.n_persist - 1) and seen[-1] == 2
    tgt, mem = select_acc_target([_obj(3, 70.0, 0.0)], 0.0, mem, cfg)     # cut-out reveals #3
    assert tgt.track_id == 3
    tgt, mem = select_acc_target([], 0.0, mem, cfg)
    assert tgt is None
