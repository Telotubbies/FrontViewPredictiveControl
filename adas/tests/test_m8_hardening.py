"""[SIM-SURROGATE] M8 hardening regressions found in review: AEB onset sign, AEB in FAULT,
and the "never raises" contract of the lateral controllers."""
from __future__ import annotations

import dataclasses
import math

import pytest

from adas.arbitration.arbiter import (ArbiterConfig, ArbiterInputs, ArbiterMemory,
                                      arbiter_step)
from adas.control.common import make_lateral_input
from adas.control.lateral_mpc import MpcConfig, MpcMemory, mpc_step
from adas.control.longitudinal import kinematic_to_command
from adas.control.lqr import LqrConfig, lqr_step
from adas.core.types import LatSource, VehicleParams
from adas.features.aeb import AebConfig, AebLevel, AebMemory, aeb_step, required_deceleration
from adas.road import tracks
from adas.safety.envelope import EnvelopeConfig
from adas.sim.lateral_harness import initial_state_on_path
from adas.supervisor.statechart import SupState

P = VehicleParams()
AEBCFG = AebConfig()
ARB = ArbiterConfig()
ENV = EnvelopeConfig()
DT = 0.05


# ---------------- AEB: only a closing gap inside the margin is a threat ----------------
def test_aeb_opening_gap_inside_margin_does_not_brake():
    """Review C1: gap 0.3 m with the lead pulling away (6.5 vs 5.0 m/s) must not be FULL AEB."""
    b = required_deceleration(0.3, 5.0, 6.5, 0.0, AEBCFG.t_sys, AEBCFG.d_margin)
    assert b == 0.0
    out, _ = aeb_step(0.3, 5.0, 6.5, 0.0, DT, AebMemory(), AEBCFG)
    assert out.accel is None and out.level is AebLevel.OFF and not out.fcw


def test_aeb_closing_inside_margin_is_full():
    b = required_deceleration(2.0, 10.0, 0.0, 0.0, AEBCFG.t_sys, AEBCFG.d_margin)
    assert b == math.inf
    out, _ = aeb_step(2.0, 10.0, 0.0, 0.0, DT, AebMemory(), AEBCFG)
    assert out.level is AebLevel.FULL and out.accel == AEBCFG.a_full


def test_aeb_lead_braking_into_the_margin_is_full():
    """Lead is faster at the sample, but its braking closes on the eaten margin after t_sys."""
    b = required_deceleration(0.5, 10.0, 12.0, -8.0, AEBCFG.t_sys, AEBCFG.d_margin)
    assert b == math.inf
    b = required_deceleration(0.3, 5.0, 6.0, -1.0, AEBCFG.t_sys, AEBCFG.d_margin)
    assert b == math.inf                 # 0.245 m opening gain < 0.445 m deficit


# ---------------- arbiter: AEB is never overridden, FAULT included (P3) ----------------
def test_fault_keeps_a_harder_aeb_demand():
    # v = 20 m/s keeps the converted AEB command (-8.78) inside the physical floor (-8.829),
    # so the survivor can be compared exactly against the AEB demand.
    v, aeb_kin = 20.0, -9.0
    inp = ArbiterInputs(state=SupState.FAULT, v=v, lat={}, a_speed=None, a_aeb_kin=aeb_kin)
    out, _ = arbiter_step(inp, ArbiterMemory(), DT, P, ENV, ARB)
    aeb_cmd = kinematic_to_command(aeb_kin, v, P)
    assert out.lon_source == "AEB"
    assert out.cmd.accel <= aeb_cmd <= ARB.a_fault
    assert out.cmd.accel >= -P.mu * 9.81      # the physical envelope still applies
    assert out.cmd.hand_brake


def test_fault_without_aeb_uses_a_fault():
    out, _ = arbiter_step(ArbiterInputs(state=SupState.FAULT, v=20.0, lat={}, a_speed=None),
                          ArbiterMemory(), DT, P, ENV, ARB)
    assert out.lon_source == "FAULT" and out.cmd.accel == ARB.a_fault


# ---------------- lateral controllers never raise ----------------
def _inp(e_y: float = 0.4):
    path = tracks.straight(100.0)
    st = initial_state_on_path(path, P, 20.0, e_y, 15.0)
    return make_lateral_input(st, path, P)


def test_lqr_degenerate_weight_reports_not_raises():
    """Review C3: r_u < 0 makes the DARE pencil degenerate (scipy raises LinAlgError)."""
    cmd = lqr_step(_inp(), P, LqrConfig(r_u=-1.0))
    assert not cmd.ok and cmd.source is LatSource.LQR and cmd.diag
    assert math.isfinite(cmd.delta)


def test_mpc_degenerate_weight_reports_not_raises():
    cmd, mem = mpc_step(_inp(), MpcMemory(u_prev=0.05), P, MpcConfig(r_u=-1.0))
    assert not cmd.ok and cmd.source is LatSource.MPC and "status" in cmd.diag
    assert cmd.delta == pytest.approx(0.05)      # holds the last applied command
    assert mem.fail_count == 1 and mem.u_plan == ()


def test_nan_ey_is_not_ok_for_both_controllers():
    bad = dataclasses.replace(_inp(), rear=dataclasses.replace(_inp().rear, e_y=math.nan))
    lqr = lqr_step(bad, P, LqrConfig())
    assert not lqr.ok and lqr.diag and math.isfinite(lqr.delta)
    cmd, mem = mpc_step(bad, MpcMemory(), P, MpcConfig())
    assert not cmd.ok and math.isfinite(cmd.delta) and mem.fail_count == 1
    assert lqr_step(_inp(), P, LqrConfig()).ok          # a good sample recovers
    assert mpc_step(_inp(), mem, P, MpcConfig())[0].ok
