"""Opt-in fixes: standstill deadlock (caution a_ff vs lattice cap) and SAFE_STOP auto-recovery."""
from dataclasses import replace

from adas.core.types import DriverInput, Health
from adas.features.speed_planner import SpeedRef
from adas.features.vru_caution import CautionOutput
from adas.road.path import Path
from adas.sim.pipeline import StackConfig, _speed_chain
from adas.control.longitudinal import SpeedCtlMemory
from adas.supervisor.statechart import SupState
from adas.supervisor.supervisor import (SupervisorConfig, SupervisorInputs, SupervisorMemory,
                                        supervisor_step)

PATH = Path.from_curvature(lambda s: 0.0, 200.0)
CAUT = CautionOutput(13.7, -1.5, 1)
CAP = lambda v: 0.336            # lattice cap, well below the caution cap


def _run(cfg, n=100):
    ref, ctl, v = SpeedRef(0.0, 0.0, 0.0), SpeedCtlMemory(), 0.0
    for _ in range(n):
        _, ref, ctl, vt = _speed_chain(SupState.ENGAGED, 20.0, PATH, 0.0, v, None, ref, ctl, cfg,
                                       CAUT, CAP)
    return ref, vt


def test_standstill_deadlock_reproduced_without_flag():
    ref, vt = _run(StackConfig(vru_caution=True))
    assert vt == 0.336 and ref.v_ref == 0.0          # the stall


def test_standstill_deadlock_fixed_with_flag():
    ref, vt = _run(StackConfig(vru_caution=True, caution_after_cap=True))
    assert vt == 0.336 and ref.v_ref > 0.2


def test_caution_ff_still_applies_when_caution_binds_and_ref_above():
    cfg = StackConfig(vru_caution=True, caution_after_cap=True)
    caut = CautionOutput(5.0, -1.5, 1)
    ref = SpeedRef(10.0, 0.0, 10.0)
    _, r2, _, vt = _speed_chain(SupState.ENGAGED, 10.0, PATH, 0.0, 10.0, None, ref,
                                SpeedCtlMemory(), cfg, caut, None)
    assert vt == 5.0 and r2.a_ref < 0.0


def _sup(cfg, health, mem):
    return supervisor_step(SupervisorInputs(health=health, driver=DriverInput(engage_request=True),
                                            v=0.0, aeb_asserting=False, init_ready=True),
                           mem, 0.05, cfg)


def _ticks(cfg, n_bad, n_good):
    mem = SupervisorMemory(state=SupState.SAFE_STOP)
    bad, good = Health(recoverable=True, lane_confidence=0.0), Health()
    states = []
    for h in [bad] * n_bad + [good] * n_good:
        st, _, _, mem = _sup(cfg, h, mem)
        states.append(st)
    return states


def test_safe_stop_latched_without_flag():
    assert set(_ticks(SupervisorConfig(), 10, 200)) == {SupState.SAFE_STOP}


def test_safe_stop_recovers_after_hysteresis_and_reengages():
    cfg = replace(SupervisorConfig(), t_safe_stop_recover=3.0)
    st = _ticks(cfg, 10, 200)
    assert st[10 + 50] is SupState.SAFE_STOP          # 2.5 s healthy: not yet
    assert SupState.STANDBY in st and st[-1] is SupState.ENGAGED


def test_safe_stop_recovery_timer_restarts_on_fault():
    cfg = replace(SupervisorConfig(), t_safe_stop_recover=3.0)
    mem = SupervisorMemory(state=SupState.SAFE_STOP)
    seq = ([Health()] * 50 + [Health(recoverable=True)] + [Health()] * 50)
    for h in seq:
        st, _, _, mem = _sup(cfg, h, mem)
    assert st is SupState.SAFE_STOP


def test_lane_kappa_max_flag_accepts_tight_corner():
    from adas.carla_bridge.run_carla import parse_args, with_extra_flags
    from adas.core.types import LaneEstimate
    from adas.safety.monitors import lane_plausible
    import inspect
    lane_kw = {f: 0.0 for f in ("e_y", "e_psi", "kappa", "width", "confidence")}
    params = inspect.signature(LaneEstimate).parameters
    lane = LaneEstimate(**{k: v for k, v in dict(lane_kw, kappa=0.149, width=3.5, confidence=1.0,
                                                 t_meas=0.0, valid=True).items() if k in params})
    base = StackConfig()
    assert not lane_plausible(lane, base.monitors)
    on = with_extra_flags(base, parse_args(["--lane-kappa-max", "0.25"]))
    assert lane_plausible(lane, on.monitors)
    assert with_extra_flags(base, parse_args([])) == base
