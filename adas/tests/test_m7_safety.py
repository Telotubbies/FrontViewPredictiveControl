"""M7: monitors, supervisor timers, envelope, arbiter (ARB-01/02, CTL-07, P4/P5)."""
from __future__ import annotations

import math
import random

import pytest

from adas.arbitration.arbiter import (ArbiterConfig, ArbiterInputs, ArbiterMemory,
                                      arbiter_step)
from adas.control.longitudinal import kinematic_to_command
from adas.core.types import ActuatorCmd, DriverInput, Health, LaneEstimate, LatSource, VehicleParams
from adas.safety.envelope import EnvelopeConfig, comfort_accel, delta_limit
from adas.safety.monitors import MonitorConfig, MonitorInputs, MonitorMemory, monitor_step
from adas.supervisor.statechart import SupState
from adas.supervisor.supervisor import (SupervisorConfig, SupervisorInputs, SupervisorMemory,
                                        supervisor_step)

P = VehicleParams()
ENV = EnvelopeConfig()
ARB = ArbiterConfig()
DT = 0.05
S = SupState


def _lane(t=0.0, **kw):
    base = dict(e_y=0.0, e_psi=0.0, kappa=0.0, width=3.5, confidence=0.9, t_meas=t)
    return LaneEstimate(**{**base, **kw})


def _mon(t=0.0, **kw):
    base = dict(t=t, frame_image=1, frame_snapshot=1, lane=_lane(t), solver_ok=True,
                compute_time=0.01, dt=DT, last_cmd=ActuatorCmd(0.0, 0.0))
    return MonitorInputs(**{**base, **kw})


# ---------------- monitors ----------------
def test_monitor_nominal_is_ok():
    h, _ = monitor_step(_mon(), MonitorMemory(), P, MonitorConfig())
    assert h.ok and h.lane_confidence == 0.9 and h.reasons == ()


@pytest.mark.parametrize("kw", [dict(kappa=0.5), dict(kappa=math.nan), dict(e_y=9.0),
                                dict(e_psi=1.2), dict(width=-1.0)])
def test_monitor_flags_implausible_lane(kw):
    h, _ = monitor_step(_mon(lane=_lane(**kw)), MonitorMemory(), P, MonitorConfig())
    assert h.recoverable and h.lane_confidence == 0.0


def test_monitor_lane_age_and_missing_lane():
    h, _ = monitor_step(_mon(t=1.0, lane=_lane(t=0.5)), MonitorMemory(), P, MonitorConfig())
    assert h.recoverable and h.lane_age == pytest.approx(0.5)
    h, _ = monitor_step(_mon(lane=None), MonitorMemory(), P, MonitorConfig())
    assert h.recoverable and math.isinf(h.lane_age) and h.lane_confidence == 0.0


def test_monitor_desync_escalates_then_clears():
    m, cfg = MonitorMemory(), MonitorConfig()
    seen = []
    for k in range(cfg.n_desync_fatal + 2):
        h, m = monitor_step(_mon(frame_image=0), m, P, cfg)
        seen.append((h.recoverable, h.fatal))
    assert seen[0] == (False, False) and seen[cfg.n_desync] == (True, False)
    assert seen[-1][1] is True
    h, m = monitor_step(_mon(), m, P, cfg)
    assert m.desync == 0 and not h.fatal          # monitor clears; the supervisor latches


def test_monitor_solver_counter_and_overrun():
    m, cfg = MonitorMemory(), MonitorConfig()
    for k in range(3):
        h, m = monitor_step(_mon(solver_ok=False, compute_time=0.06), m, P, cfg)
        assert h.solver_fail_count == k + 1
    assert h.recoverable                            # 3 overruns
    h, m = monitor_step(_mon(), m, P, cfg)
    assert h.solver_fail_count == 0 and h.ok


def test_monitor_command_plausibility():
    h, _ = monitor_step(_mon(last_cmd=ActuatorCmd(math.nan, 0.0)), MonitorMemory(), P,
                        MonitorConfig())
    assert h.fatal
    h, _ = monitor_step(_mon(last_cmd=ActuatorCmd(0.9, 0.0)), MonitorMemory(), P, MonitorConfig())
    assert h.recoverable and not h.fatal


def test_monitor_frame_stall():
    m, cfg = MonitorMemory(), MonitorConfig()
    _, m = monitor_step(_mon(t=1.0), m, P, cfg)
    h, m = monitor_step(_mon(t=1.1, frame_snapshot=-1), m, P, cfg)
    assert not h.frame_stall
    h, m = monitor_step(_mon(t=1.2, frame_snapshot=-1), m, P, cfg)
    assert h.frame_stall


def test_monitor_exception_severity():
    h, _ = monitor_step(_mon(exception="perception: boom"), MonitorMemory(), P, MonitorConfig())
    assert h.recoverable and not h.fatal and any("M6" in r for r in h.reasons)
    h, _ = monitor_step(_mon(exception="control: boom", exception_fatal=True), MonitorMemory(), P,
                        MonitorConfig())
    assert h.fatal


# ---------------- supervisor ----------------
def _sup_run(seq, mem=None, cfg=SupervisorConfig()):
    mem = mem or SupervisorMemory()
    states = []
    for inp in seq:
        st, _, _, mem = supervisor_step(inp, mem, DT, cfg)
        states.append(st)
    return states, mem


def _si(h=Health(lane_confidence=0.9), d=DriverInput(), v=10.0, **kw):
    return SupervisorInputs(health=h, driver=d, v=v, aeb_asserting=kw.pop("aeb", False), **kw)


def _to_engaged():
    seq = [_si(init_ready=True)] + [_si()] * 20 + [_si(d=DriverInput(engage_request=True))]
    states, mem = _sup_run(seq)
    assert states[0] is S.STANDBY and states[-1] is S.ENGAGED
    return mem


def test_engage_requires_hysteresis_of_health():
    states, _ = _sup_run([_si(init_ready=True), _si(d=DriverInput(engage_request=True))])
    assert states[-1] is S.STANDBY                  # healthy for < T_hyst
    _to_engaged()


def test_engage_blocked_while_aeb_asserting_or_too_fast():
    seq = [_si(init_ready=True)] + [_si()] * 20
    _, mem = _sup_run(seq)
    s, _ = _sup_run([_si(d=DriverInput(engage_request=True), aeb=True)], mem)
    assert s[-1] is S.STANDBY
    s, _ = _sup_run([_si(d=DriverInput(engage_request=True), v=20.0)], mem)
    assert s[-1] is S.STANDBY


def test_init_timeout_goes_fault():
    states, _ = _sup_run([_si()] * int(5.0 / DT + 2))
    assert states[-1] is S.FAULT


def test_degraded_then_recover_with_hysteresis():
    mem = _to_engaged()
    s, mem = _sup_run([_si(h=Health(lane_confidence=0.3))], mem)
    assert s[-1] is S.DEGRADED
    s, mem = _sup_run([_si()] * 19, mem)
    assert s[-1] is S.DEGRADED                      # < T_hyst of good health
    s, mem = _sup_run([_si()] * 2, mem)
    assert s[-1] is S.ENGAGED


def test_degraded_timeout_goes_mrm_within_l1_bound():
    mem = _to_engaged()
    bad = _si(h=Health(lane_confidence=0.3, recoverable=True))
    s, mem = _sup_run([bad] * 300, mem)
    k_deg = s.index(S.DEGRADED)
    k_mrm = s.index(S.MRM)
    assert (k_mrm - k_deg) * DT <= 10.0 + 2 * DT    # L1 bound T_deg,max + 2 dt


def test_mrm_to_safe_stop_and_latch():
    mem = _to_engaged()
    s, mem = _sup_run([_si(h=Health(lane_confidence=0.9, frame_stall=True))], mem)
    assert s[-1] is S.MRM
    # healthy again + engage request: MRM must NOT go back to ENGAGED
    s, mem = _sup_run([_si(d=DriverInput(engage_request=True))] * 40, mem)
    assert set(s) == {S.MRM}
    s, mem = _sup_run([_si(v=0.0)] * 11, mem)
    assert s[-1] is S.SAFE_STOP
    s, mem = _sup_run([_si(v=0.0, d=DriverInput(reset_to_standby=True))], mem)
    assert s[-1] is S.STANDBY


def test_fatal_latch_survives_monitor_clearing_and_reset_shuts_down():
    mem = _to_engaged()
    s, mem = _sup_run([_si(h=Health(fatal=True))], mem)
    assert s[-1] is S.FAULT
    s, mem = _sup_run([_si()] * 50, mem)            # monitor clears -> still FAULT
    assert set(s) == {S.FAULT}
    s, mem = _sup_run([_si(d=DriverInput(reset_and_restart=True))], mem)
    assert s[-1] is S.SHUTDOWN and not mem.fatal_latched


def test_driver_takeover_from_mrm():
    mem = _to_engaged()
    s, mem = _sup_run([_si(h=Health(collision=True, lane_confidence=0.9))], mem)
    assert s[-1] is S.MRM
    s, mem = _sup_run([_si(d=DriverInput(takeover=True))], mem)
    assert s[-1] is S.STANDBY


# ---------------- envelope ----------------
def test_delta_limit_bounds_lateral_accel():
    L = P.l_f + P.l_r
    for v in (5.0, 10.0, 20.0, 30.0):
        lim = delta_limit(v, P, ENV)
        assert lim <= P.delta_max
        assert v * v * math.tan(lim) / L <= ENV.a_y_env + 1e-9


def test_comfort_accel_jerk_asymmetric():
    assert comfort_accel(2.0, 0.0, DT, ENV) == pytest.approx(ENV.j_max * DT)
    assert comfort_accel(-3.5, 0.0, DT, ENV) == pytest.approx(-ENV.j_brake * DT)
    assert comfort_accel(-10.0, -3.5, DT, ENV) == pytest.approx(-3.5)


# ---------------- arbiter ----------------
def _arb(state, mem=ArbiterMemory(), **kw):
    base = dict(state=state, v=15.0, lat={LatSource.MPC: 0.01, LatSource.PURE_PURSUIT: 0.02},
                a_speed=0.5)
    return arbiter_step(ArbiterInputs(**{**base, **kw}), mem, DT, P, ENV, ARB)


def test_one_command_per_tick_in_every_state_but_shutdown():
    for st in SupState:
        out, _ = _arb(st)
        assert (out.cmd is None) == (st is S.SHUTDOWN)
        if out.cmd is not None:
            assert isinstance(out.cmd, ActuatorCmd)


def test_lateral_priority_by_state():
    assert _arb(S.ENGAGED)[0].lat_source is LatSource.MPC
    assert _arb(S.DEGRADED)[0].lat_source is LatSource.PURE_PURSUIT
    assert _arb(S.ENGAGED, lat={LatSource.PURE_PURSUIT: 0.02})[0].lat_source is LatSource.PURE_PURSUIT
    out, _ = _arb(S.ENGAGED, lat={}, mem=ArbiterMemory(delta_prev=0.03))
    assert out.lat_source is LatSource.HOLD and out.cmd.delta == pytest.approx(0.03)


def test_bumpless_transfer_rate_bound():
    mem = ArbiterMemory(delta_prev=0.0, lat_source=LatSource.MPC)
    out, mem2 = _arb(S.DEGRADED, mem=mem, lat={LatSource.PURE_PURSUIT: 0.2})
    assert out.switched
    assert abs(out.cmd.delta - 0.0) <= P.delta_rate_max * DT + 1e-12


def test_aeb_never_overridden_random():
    rng = random.Random(7)
    for _ in range(2000):
        st = rng.choice([S.STANDBY, S.ENGAGED, S.DEGRADED, S.MRM, S.INIT, S.SAFE_STOP])
        v = rng.uniform(0.0, 30.0)
        aeb = rng.uniform(-8.0, -2.0)
        mem = ArbiterMemory(accel_prev=rng.uniform(-8.0, 2.0),
                            a_mrm_ramp=rng.choice([None, rng.uniform(-3.0, 0.0)]))
        out, _ = _arb(st, mem=mem, v=v, a_speed=rng.uniform(-3.5, 2.0),
                      a_acc_kin=rng.choice([None, rng.uniform(-3.5, 2.0)]), a_aeb_kin=aeb,
                      a_driver=rng.uniform(-2.0, 2.0))
        want = max(kinematic_to_command(aeb, v, P), -P.mu * 9.81)
        assert out.cmd.accel <= want + 1e-9, (st, out)


def test_aeb_onset_bypasses_comfort_jerk():
    out, _ = _arb(S.ENGAGED, mem=ArbiterMemory(accel_prev=0.0), v=10.0, a_aeb_kin=-8.0)
    assert out.lon_source == "AEB"
    assert out.cmd.accel == pytest.approx(max(kinematic_to_command(-8.0, 10.0, P), -P.mu * 9.81))


def test_acc_demand_converted_to_command_space():
    out, _ = _arb(S.ENGAGED, mem=ArbiterMemory(accel_prev=0.2), v=20.0, a_speed=1.0,
                  a_acc_kin=0.0)
    assert out.lon_source == "ACC"
    assert out.cmd.accel == pytest.approx(kinematic_to_command(0.0, 20.0, P))


def test_mrm_ramp_monotone_and_bounded():
    mem = ArbiterMemory(accel_prev=1.0)
    prev = math.inf
    for _ in range(40):
        out, mem = _arb(S.MRM, mem=mem)
        assert out.cmd.accel <= prev + 1e-12
        assert out.cmd.accel >= ARB.a_mrm - 1e-12
        prev = out.cmd.accel
    assert prev == pytest.approx(ARB.a_mrm)


def test_mrm_respects_harder_acc_demand():
    out, _ = _arb(S.MRM, mem=ArbiterMemory(accel_prev=0.0), v=10.0, a_acc_kin=-3.4)
    assert out.lon_source == "ACC"


def test_fault_holds_steering_and_brakes():
    out, _ = _arb(S.FAULT, mem=ArbiterMemory(delta_prev=0.04, accel_prev=1.0))
    assert out.cmd.delta == 0.04 and out.cmd.accel == ARB.a_fault and out.cmd.hand_brake


def test_envelope_p5_random_sequence():
    """P5: outside FAULT, |delta| <= delta_lim(v) and |d delta| <= rate*dt on every tick."""
    rng = random.Random(3)
    mem = ArbiterMemory()
    for _ in range(3000):
        st = rng.choice([S.STANDBY, S.ENGAGED, S.DEGRADED, S.MRM, S.INIT])
        v = rng.uniform(0.0, 30.0)
        lat = {src: rng.uniform(-1.0, 1.0) for src in rng.sample(list(LatSource), 2)}
        out, mem2 = _arb(st, mem=mem, v=v, lat=lat, delta_driver=rng.uniform(-1, 1))
        assert abs(out.cmd.delta) <= delta_limit(v, P, ENV) + 1e-12
        # rate bound holds unless the speed-dependent magnitude limit forced a larger step
        stepped = abs(out.cmd.delta - mem.delta_prev)
        assert stepped <= P.delta_rate_max * DT + 1e-12 or \
            abs(out.cmd.delta) == pytest.approx(delta_limit(v, P, ENV))
        assert -P.mu * 9.81 - 1e-12 <= out.cmd.accel <= P.a_max + 1e-12
        mem = mem2


def test_signal_demand_joins_the_nominal_min():
    mem = ArbiterMemory(accel_prev=-1.0)
    base, _ = _arb(S.ENGAGED, mem=mem, a_speed=0.5, a_acc_kin=0.2)
    out, _ = _arb(S.ENGAGED, mem=mem, a_speed=0.5, a_acc_kin=0.2, a_signal_kin=-1.2)
    assert base.lon_source == "ACC" and out.lon_source == "SIGNAL"
    assert out.cmd.accel == pytest.approx(kinematic_to_command(-1.2, 15.0, P))
    harder, _ = _arb(S.DEGRADED, mem=mem, a_acc_kin=-2.5, a_signal_kin=-1.2)
    assert harder.lon_source == "ACC"
    aeb, _ = _arb(S.ENGAGED, mem=mem, a_signal_kin=-1.2, a_aeb_kin=-6.0)
    assert aeb.lon_source == "AEB"


def test_signal_none_changes_nothing():
    mem = ArbiterMemory(accel_prev=-1.0)
    a, _ = _arb(S.ENGAGED, mem=mem, a_acc_kin=0.2)
    b, _ = _arb(S.ENGAGED, mem=mem, a_acc_kin=0.2, a_signal_kin=None)
    assert a == b
