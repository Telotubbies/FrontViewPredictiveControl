"""M6: LDW (TLC), LKA, BSW/LCA inhibit, TSR. Includes no-absorbing-state checks (review M12)."""
import math

import numpy as np
import pytest

from adas.control.common import make_lateral_input
from adas.control.longitudinal import resistance_ff
from adas.control.lqr import LqrConfig, lqr_step
from adas.core.types import ActuatorCmd, LaneEstimate, ObjectKind, ObjectTrack, VehicleParams
from adas.features.bsw import BswConfig, BswMemory, bsw_step, closing_from_behind, in_blind_zone
from adas.features.ldw import (LdwConfig, LdwMemory, LdwState, LkaConfig, LkaMemory, Side,
                               ldw_step, lka_step, time_to_line_crossing)
from adas.features.tsr import TsrConfig, TsrMemory, tsr_reset, tsr_step
from adas.road import tracks
from adas.vehicle.plant import PlantState, plant_step

P = VehicleParams()
DT = 0.05
W_LANE = 3.5


def _lane(e_y, e_psi, conf=1.0, valid=True):
    return LaneEstimate(e_y=e_y, e_psi=e_psi, kappa=0.0, width=W_LANE, confidence=conf,
                        t_meas=0.0, valid=valid)


# ---------- TLC ----------
def test_tlc_formula_cases():
    t, side = time_to_line_crossing(0.6, 0.02, 20.0, W_LANE, 1.85)
    assert side is Side.RIGHT and t == pytest.approx((1.75 - 0.925 - 0.6) / (20 * math.sin(0.02)))
    t, side = time_to_line_crossing(0.6, -0.02, 20.0, W_LANE, 1.85)         # drifting left
    assert side is Side.LEFT and t == pytest.approx((1.75 - 0.925 + 0.6) / (20 * math.sin(0.02)))
    assert time_to_line_crossing(0.3, 0.0, 20.0, W_LANE, 1.85) == (math.inf, Side.NONE)
    assert time_to_line_crossing(1.0, 0.01, 20.0, W_LANE, 1.85)[0] == 0.0   # already over
    with pytest.raises(ValueError):
        time_to_line_crossing(math.nan, 0.0, 20.0, W_LANE, 1.85)


@pytest.mark.parametrize("e_y0,e_psi", [(0.0, 0.02), (0.4, 0.01), (-0.3, -0.03)])
def test_tlc_matches_plant_constant_drift(e_y0, e_psi):
    """Straight lane, no steering, speed held: predicted TLC at t0 = simulated body-centre-section
    edge crossing time, within one step. (The leading front CORNER crosses earlier by up to
    (L_body/2) sin(e_psi)/e_y_dot - documented limitation of the constant-drift formula.)"""
    v = 20.0
    s = PlantState(x=0.0, y=e_y0, psi=e_psi, v=v)
    tlc, side = time_to_line_crossing(e_y0, e_psi, v, W_LANE, P.width)
    sgn = 1.0 if side is Side.RIGHT else -1.0
    t = 0.0
    while sgn * s.y + 0.5 * P.width < 0.5 * W_LANE:
        s = plant_step(s, ActuatorCmd(0.0, resistance_ff(s.v, P)), P, DT)
        t += DT
        assert t < 20.0
    assert t == pytest.approx(tlc, abs=DT + 0.02)


# ---------- LDW ----------
def _drift_run(indicator=Side.NONE, e_y0=0.0, e_psi=0.02, v=20.0, t_end=4.0):
    s, mem, rows = PlantState(y=e_y0, psi=e_psi, v=v), LdwMemory(), []
    for k in range(int(t_end / DT)):
        lane = _lane(s.y, s.psi)
        out, mem = ldw_step(True, lane, s.v, indicator, DT, mem, LdwConfig())
        tlc_true, _ = time_to_line_crossing(s.y, s.psi, s.v, W_LANE, P.width)
        crossed = abs(s.y) + 0.5 * P.width >= 0.5 * W_LANE
        rows.append((k * DT, out.state, out.side, tlc_true, crossed))
        s = plant_step(s, ActuatorCmd(0.0, resistance_ff(s.v, P)), P, DT)
    return rows


def test_ldw_warns_at_tlc_threshold_before_crossing():
    rows = _drift_run()
    i = next(i for i, r in enumerate(rows) if r[1] is LdwState.WARN)
    assert rows[i][3] < 1.0 <= rows[i - 1][3]
    assert rows[i][2] is Side.RIGHT and not rows[i][4]
    i_cross = next(i for i, r in enumerate(rows) if r[4])
    assert (i_cross - i) * DT >= 1.0 - DT                 # >= ~1 s of warning before crossing


def test_ldw_silent_with_indicator_on_departure_side_only():
    assert all(r[1] is not LdwState.WARN for r in _drift_run(indicator=Side.RIGHT))
    assert any(r[1] is LdwState.WARN for r in _drift_run(indicator=Side.LEFT))


def test_ldw_indicator_during_warning_releases_immediately():
    cfg, mem = LdwConfig(), LdwMemory()
    out, mem = ldw_step(True, _lane(0.6, 0.02), 20.0, Side.NONE, DT, mem, cfg)
    assert out.state is LdwState.WARN
    out, mem = ldw_step(True, _lane(0.6, 0.02), 20.0, Side.RIGHT, DT, mem, cfg)
    assert out.state is LdwState.ARMED


def test_ldw_hysteresis_and_min_on_time_prevent_chatter():
    cfg, mem = LdwConfig(), LdwMemory()
    rng = np.random.default_rng(0)
    states = []
    # e_y chosen so TLC hovers around t_warn: dist / (v sin e_psi) ~ 1.0 +- 0.1
    rate = 20.0 * math.sin(0.02)
    for _ in range(200):
        tlc_want = 1.0 + rng.uniform(-0.1, 0.1)
        e_y = 0.5 * W_LANE - 0.5 * cfg.vehicle_width - tlc_want * rate
        out, mem = ldw_step(True, _lane(e_y, 0.02), 20.0, Side.NONE, DT, mem, cfg)
        states.append(out.state)
    onsets = sum(1 for a, b in zip(states, states[1:]) if a is not LdwState.WARN and b is LdwState.WARN)
    assert onsets <= 1
    # min on-time: one tick below threshold then clear -> WARN still lasts >= t_min_on
    mem, seq = LdwMemory(), []
    for k in range(40):
        e_y = 0.6 if k == 0 else 0.0
        out, mem = ldw_step(True, _lane(e_y, 0.02 if k == 0 else 0.0), 20.0, Side.NONE, DT, mem, cfg)
        seq.append(out.state)
    n_warn = sum(1 for s in seq if s is LdwState.WARN)
    assert n_warn * DT >= cfg.t_min_on - 1e-9 and seq[-1] is LdwState.ARMED


@pytest.mark.parametrize("kwargs", [dict(permitted=False), dict(v=10.0), dict(conf=0.3),
                                    dict(valid=False), dict(lane_none=True)])
def test_ldw_off_when_unavailable_even_from_warn(kwargs):
    cfg = LdwConfig()
    _, mem = ldw_step(True, _lane(0.6, 0.02), 20.0, Side.NONE, DT, LdwMemory(), cfg)
    assert mem.state is LdwState.WARN
    lane = None if kwargs.get("lane_none") else _lane(0.6, 0.02, kwargs.get("conf", 1.0),
                                                      kwargs.get("valid", True))
    out, mem = ldw_step(kwargs.get("permitted", True), lane, kwargs.get("v", 20.0), Side.NONE,
                        DT, mem, cfg)
    assert out.state is LdwState.OFF and mem == LdwMemory()


def test_ldw_no_absorbing_state():
    """From any state reached by random inputs, benign inputs return to ARMED within t_min_on+dt,
    and unavailability returns to OFF in one tick."""
    cfg, rng = LdwConfig(), np.random.default_rng(1)
    for trial in range(200):
        mem = LdwMemory()
        for _ in range(rng.integers(1, 30)):
            lane = _lane(rng.uniform(-1.2, 1.2), rng.uniform(-0.05, 0.05), rng.uniform(0, 1))
            _, mem = ldw_step(bool(rng.integers(0, 2)), lane, rng.uniform(0, 35),
                              Side(rng.choice(["NONE", "LEFT", "RIGHT"])), DT, mem, cfg)
        m2 = mem
        for _ in range(int(cfg.t_min_on / DT) + 2):
            out, m2 = ldw_step(True, _lane(0.0, 0.0), 20.0, Side.NONE, DT, m2, cfg)
        assert out.state is LdwState.ARMED, trial
        out, _ = ldw_step(False, None, 20.0, Side.NONE, DT, mem, cfg)
        assert out.state is LdwState.OFF


# ---------- LKA ----------
def test_lka_overlay_bounded_rate_limited_and_released():
    cfg, mem = LkaConfig(), LkaMemory()
    warn = ldw_step(True, _lane(0.6, 0.02), 20.0, Side.NONE, DT, LdwMemory(), LdwConfig())[0]
    armed = ldw_step(True, _lane(0.0, 0.0), 20.0, Side.NONE, DT, LdwMemory(), LdwConfig())[0]
    deltas, actives = [], []
    for k in range(80):
        lane = _lane(0.6, 0.02) if k < 30 else _lane(0.0, 0.0)     # settled after k=30
        d, mem = lka_step(warn if k < 30 else armed, lane, False, 0.01, -0.5, DT, mem, cfg)
        deltas.append(d - 0.01)
        actives.append(mem.active)
    deltas = np.array(deltas)
    assert np.all(np.abs(deltas) <= cfg.delta_auth + 1e-12)
    assert np.all(np.abs(np.diff(np.r_[0.0, deltas])) <= cfg.rate_max * DT + 1e-12)
    assert deltas[29] == pytest.approx(-cfg.delta_auth)
    n_settle = int(round(cfg.t_settle / DT))
    assert actives[30 + n_settle - 2] and not actives[30 + n_settle]   # release edge after t_settle
    assert abs(deltas[-1]) < 1e-12


def test_lka_releases_immediately_on_driver_intent_or_unavailable():
    cfg = LkaConfig()
    warn = ldw_step(True, _lane(0.6, 0.02), 20.0, Side.NONE, DT, LdwMemory(), LdwConfig())[0]
    _, mem = lka_step(warn, _lane(0.6, 0.02), False, 0.0, -0.5, DT, LkaMemory(), cfg)
    assert mem.active
    assert not lka_step(warn, _lane(0.6, 0.02), True, 0.0, -0.5, DT, mem, cfg)[1].active
    off = ldw_step(False, None, 20.0, Side.NONE, DT, LdwMemory(), LdwConfig())[0]
    assert not lka_step(off, None, False, 0.0, -0.5, DT, mem, cfg)[1].active


@pytest.mark.parametrize("e_psi", [0.02, -0.03, 0.05])
def test_lka_prevents_departure_on_plant(e_psi):
    """Hands-off driver (delta=0) drifting; LKA (LQR as lane-keep law) keeps the body inside the
    lane for 30 s. LKA is departure PREVENTION, not centring: after a settled release the residual
    heading may drift again, so re-activations are expected but must be few (no chatter / limit
    cycle - the failure mode of the first design, see ldw.py). Without LKA the vehicle departs."""
    path = tracks.straight(1000.0)
    t_end = 30.0

    def run(lka_on: bool):
        s, lmem, kmem = PlantState(x=5.0, y=0.0, psi=e_psi, v=20.0), LdwMemory(), LkaMemory()
        worst, activations, was = 0.0, 0, False
        for _ in range(int(t_end / DT)):
            lane = _lane(s.y, s.psi)
            out, lmem = ldw_step(True, lane, s.v, Side.NONE, DT, lmem, LdwConfig())
            lk = lqr_step(make_lateral_input(s, path, P), P, LqrConfig()).delta
            delta, kmem = lka_step(out, lane, False, 0.0, lk, DT, kmem, LkaConfig())
            activations += int(kmem.active and not was)
            was = kmem.active
            s = plant_step(s, ActuatorCmd(delta if lka_on else 0.0, resistance_ff(s.v, P)), P, DT)
            worst = max(worst, abs(s.y) + 0.5 * P.width)
        return worst, activations

    assert run(False)[0] > 0.5 * W_LANE
    worst, activations = run(True)
    assert worst < 0.5 * W_LANE, f"edge at {worst:.2f} m"
    assert activations <= t_end / 5.0, f"{activations} activations in {t_end} s"


# ---------- BSW / LCA ----------
def _car(i, x, y, v_rel=0.0):
    return ObjectTrack(track_id=i, x_rel=x, y_rel=y, v_rel_x=v_rel)


def test_blind_zone_geometry():
    cfg = BswConfig()
    assert in_blind_zone(_car(1, -6.0, 3.5), Side.RIGHT, cfg)
    assert not in_blind_zone(_car(1, -6.0, 3.5), Side.LEFT, cfg)
    assert in_blind_zone(_car(1, -6.0, -3.5), Side.LEFT, cfg)
    assert not in_blind_zone(_car(1, 10.0, 3.5), Side.RIGHT, cfg)       # ahead
    assert not in_blind_zone(_car(1, -20.0, 3.5), Side.RIGHT, cfg)      # far behind
    assert not in_blind_zone(_car(1, -6.0, 0.0), Side.RIGHT, cfg)       # same lane behind
    assert not in_blind_zone(_car(1, -6.0, 7.5), Side.RIGHT, cfg)       # two lanes over
    sign = ObjectTrack(track_id=2, x_rel=-6.0, y_rel=3.5, v_rel_x=0.0, kind=ObjectKind.SIGN)
    assert not in_blind_zone(sign, Side.RIGHT, cfg)


def test_closing_vehicle_ttc():
    cfg = BswConfig()
    assert closing_from_behind(_car(1, -30.0, 3.5, v_rel=10.0), Side.RIGHT, cfg)    # gap 20.6, ttc 2.1
    assert not closing_from_behind(_car(1, -30.0, 3.5, v_rel=3.0), Side.RIGHT, cfg)
    assert not closing_from_behind(_car(1, -30.0, 3.5, v_rel=-5.0), Side.RIGHT, cfg)
    assert not closing_from_behind(_car(1, -100.0, 3.5, v_rel=40.0), Side.RIGHT, cfg)


def test_bsw_debounce_levels_and_lca_inhibit():
    cfg, mem = BswConfig(), BswMemory()
    beside = [_car(1, -6.0, 3.5)]
    out, mem = bsw_step(beside, Side.NONE, mem, cfg)
    assert out.right_level == 0                                  # one-tick blip not enough
    out, mem = bsw_step([], Side.NONE, mem, cfg)
    out, mem = bsw_step(beside, Side.NONE, mem, cfg)
    out, mem = bsw_step(beside, Side.NONE, mem, cfg)
    assert out.right_level == 1 and out.left_level == 0
    out, mem = bsw_step(beside, Side.RIGHT, mem, cfg)
    assert out.right_level == 2
    assert out.lane_change_inhibited(Side.RIGHT) and not out.lane_change_inhibited(Side.LEFT)
    for k in range(cfg.n_off):
        out, mem = bsw_step([], Side.RIGHT, mem, cfg)
        assert out.right_level == (2 if k < cfg.n_off - 1 else 0)   # release edge after n_off
    assert not out.lane_change_inhibited(Side.RIGHT)


# ---------- TSR ----------
def _sign(x, limit, y=4.0):
    return ObjectTrack(track_id=9, x_rel=x, y_rel=y, v_rel_x=-20.0, kind=ObjectKind.SIGN,
                       speed_limit=limit)


def test_tsr_confirm_persist_supersede_reset():
    cfg, mem = TsrConfig(), TsrMemory()
    seq = []
    for k in range(cfg.n_confirm):
        v, mem = tsr_step([_sign(50.0 - k, 22.22)], mem, cfg)
        seq.append(v)
    assert seq[:-1] == [None] * (cfg.n_confirm - 1) and seq[-1] == pytest.approx(22.22)
    v, mem = tsr_step([], mem, cfg)
    assert v == pytest.approx(22.22)                             # persists out of view
    for _ in range(cfg.n_confirm):
        v, mem = tsr_step([_sign(40.0, 13.89)], mem, cfg)
    assert v == pytest.approx(13.89)                             # superseded
    assert tsr_reset().v_limit is None


def test_tsr_rejects_flicker_and_implausible():
    cfg, mem = TsrConfig(), TsrMemory()
    for k in range(10):
        v, mem = tsr_step([_sign(40.0, 22.22 if k % 2 else 13.89)], mem, cfg)
    assert v is None
    for bad in (math.nan, 0.5, 100.0):
        v, mem = tsr_step([_sign(40.0, bad)] * 1, TsrMemory(), cfg)
        assert v is None
    v, _ = tsr_step([_sign(100.0, 22.22)], TsrMemory(), cfg)    # outside relevance window
    assert v is None
