import dataclasses
import random

import pytest

from adas.safety.perception_health import (DEGRADED, HANDOVER, MRM, OK, HealthConfig,
                                           HealthInputs, HealthState, health_step)

CFG = HealthConfig()


def nominal(i, rng=None):
    j = rng.gauss(0, 1) if rng else 0.0
    return HealthInputs(luma_mean=110 + 5 * j, luma_var=900 + 50 * j, frame_hash=i,
                        latency_ms=30 + 3 * abs(j), lane_conf=0.9 - 0.02 * abs(j),
                        depth_range=20.0 + j * 0.3, track_range=20.0)


def run(n, make, state=None, cfg=CFG):
    st, outs = state or HealthState(), []
    for i in range(n):
        st, o = health_step(st, make(i), cfg)
        outs.append(o)
    return st, outs


@pytest.mark.parametrize("reason,patch", [
    ("PH:dark", dict(luma_mean=5.0)),
    ("PH:blocked", dict(luma_var=2.0)),
    ("PH:latency", dict(latency_ms=200.0)),
    ("PH:lane_conf", dict(lane_conf=0.1)),
    ("PH:depth", dict(depth_range=40.0)),
])
def test_each_fault_trips(reason, patch):
    def mk(i):
        return dataclasses.replace(nominal(i), **patch)

    _, outs = run(30, mk)
    assert reason in outs[-1].reasons and outs[-1].level != OK
    assert outs[0].level == OK  # debounced


def test_frozen_frame():
    _, outs = run(20, lambda i: dataclasses.replace(nominal(i), frame_hash=7))
    assert "PH:frozen" in outs[-1].reasons


def dark(i):
    return HealthInputs(luma_mean=1.0, luma_var=0.0, frame_hash=0, latency_ms=30, lane_conf=0.9)


def test_escalation_timeline_matches_config():
    _, outs = run(int(4.0 / CFG.dt), dark)
    first = next(i for i, o in enumerate(outs) if o.level == DEGRADED)
    hand = next(i for i, o in enumerate(outs) if o.level == HANDOVER)
    mrm = next(i for i, o in enumerate(outs) if o.level == MRM)
    assert (hand - first) * CFG.dt == pytest.approx(CFG.t_handover, abs=CFG.dt)
    assert (mrm - hand) * CFG.dt == pytest.approx(CFG.t_mrm, abs=CFG.dt)


def test_latched_then_recovers_after_healthy_streak():
    st, _ = run(10, dark)  # DEGRADED, before handover
    st, outs = run(CFG.n_recover + CFG.n_off + 5, nominal, st)
    assert outs[CFG.n_off - 2].level == DEGRADED          # latched while healthy streak builds
    assert outs[-1].level == OK and outs[-1].reasons == ()


def test_nominal_stays_ok_1000_ticks():
    rng = random.Random(1)
    _, outs = run(1000, lambda i: nominal(i, rng))
    assert all(o.level == OK and o.reasons == () for o in outs)


@pytest.mark.parametrize("name,mk", [
    ("camera_drop", lambda i: HealthInputs(luma_mean=None, luma_var=None, frame_hash=0,
                                           latency_ms=30, lane_conf=0.9)),
    ("2x_latency", lambda i: dataclasses.replace(nominal(i), latency_ms=120.0)),
])
def test_fault_injection_reaches_mrm(name, mk):
    _, outs = run(int(5.0 / CFG.dt), mk)
    assert outs[-1].level == MRM
