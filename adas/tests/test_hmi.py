"""DMS escalation + steering-torque override model: timer boundaries, order, reset, 50 N bound.

[SIM-SURROGATE] Timings are as read from UN R171 00 series and UN R79 rev4 5.6.2.2.5 (see
adas/hmi/README.md). These tests check the surrogate's own behaviour; they are not a compliance
or type-approval test.
"""
from __future__ import annotations

import pytest

from adas.arbitration.arbiter import ArbiterConfig
from adas.hmi.driver_state import DriverScript, DriverSignals, signals_at
from adas.hmi.escalation import (HmiConfig, HmiLevel, HmiMemory, HmiOutput, HmiReason,
                                 escalation_step)
from adas.hmi.steering_torque import (OverrideMemory, TorqueConfig, override_detect,
                                      steering_torque)

DT = 0.1
L = HmiLevel
R = HmiReason


def _drive(profile: str, t_end: float, hands_on: bool = False, eyes_on: bool = True,
           responsive: bool = True, engaged: bool = True, cfg: HmiConfig | None = None,
           dt: float = DT) -> tuple[HmiOutput, HmiMemory]:
    """Fresh run of t_end seconds; returns (last output, memory)."""
    cfg = cfg if cfg is not None else HmiConfig(profile=profile)
    sig = DriverSignals(hands_on, eyes_on, 0.0, responsive)
    mem: HmiMemory = HmiMemory()
    out: HmiOutput | None = None
    for _ in range(int(round(t_end / dt))):
        out, mem = escalation_step(sig, engaged, mem, cfg, dt)
    assert out is not None
    return out, mem


def _at(profile: str, t: float, **kwargs) -> HmiOutput:
    return _drive(profile, t, **kwargs)[0]


# ---------------------------------- driver script ----------------------------------

def test_driver_script_windows_and_boundaries():
    script: DriverScript = (
        (0.0, 2.0, "eyes_on_road", False),
        (2.0, 10.0, "hands_on", False),
        (3.0, 4.0, "torque_nm", 5.5),
    )
    assert signals_at(script, 1.0) == DriverSignals(True, False, 0.0, True)
    assert signals_at(script, 2.0) == DriverSignals(False, True, 0.0, True)
    assert signals_at(script, 3.5).torque_nm == 5.5
    assert signals_at(script, 4.0).torque_nm == 0.0       # half-open window
    assert signals_at(script, 10.0) == DriverSignals(True, True, 0.0, True)


def test_driver_script_later_event_wins_on_overlap():
    script: DriverScript = ((0.0, 10.0, "hands_on", False), (5.0, 6.0, "hands_on", True))
    assert signals_at(script, 5.5).hands_on is True
    assert signals_at(script, 6.5).hands_on is False


# ------------------------------------ R171 ------------------------------------

def test_r171_hands_off_level_boundaries():
    assert _at("R171", 4.9).level is L.NONE
    assert _at("R171", 5.1).level is L.VISUAL
    assert _at("R171", 5.1).reason is R.HANDS_OFF
    assert _at("R171", 14.9).level is L.VISUAL
    assert _at("R171", 15.1).level is L.ACOUSTIC
    assert _at("R171", 15.1).reason is R.HANDS_OFF
    assert _at("R171", 24.9).level is L.ACOUSTIC
    assert _at("R171", 25.1).level is L.RMF_REQUEST
    assert _at("R171", 25.1).reason is R.HANDS_OFF


def test_r171_eyes_off_level_boundaries():
    assert _at("R171", 4.9, hands_on=True, eyes_on=False).level is L.NONE
    assert _at("R171", 5.1, hands_on=True, eyes_on=False).level is L.VISUAL
    assert _at("R171", 5.1, hands_on=True, eyes_on=False).reason is R.EYES_OFF
    assert _at("R171", 7.9, hands_on=True, eyes_on=False).level is L.VISUAL
    assert _at("R171", 8.1, hands_on=True, eyes_on=False).level is L.ACOUSTIC
    assert _at("R171", 17.9, hands_on=True, eyes_on=False).level is L.ACOUSTIC
    assert _at("R171", 18.1, hands_on=True, eyes_on=False).level is L.RMF_REQUEST


def test_r171_escalation_is_ordered():
    levels = [_at("R171", t).level for t in (1.0, 6.0, 9.0, 16.0, 26.0)]
    assert levels == [L.NONE, L.VISUAL, L.VISUAL, L.ACOUSTIC, L.RMF_REQUEST]


def test_r171_both_conditions_higher_level_wins_tie_goes_to_hands():
    both_off = _at("R171", 9.0, hands_on=False, eyes_on=False)
    assert both_off.level is L.ACOUSTIC and both_off.reason is R.EYES_OFF
    tie = _at("R171", 16.0, hands_on=False, eyes_on=False)   # both at ACOUSTIC
    assert tie.level is L.ACOUSTIC and tie.reason is R.HANDS_OFF


def test_r171_rmf_output_fields():
    out = _at("R171", 26.1)
    assert out.level is L.RMF_REQUEST and out.request_rmf and out.hazard_lights
    assert not out.request_disengage
    assert out.t_level == pytest.approx(1.1, abs=1e-6)
    assert out.t_hands_off == pytest.approx(26.1, abs=1e-6)


def test_r171_unresponsive_driver_reaches_rmf_at_acoustic_onset():
    assert _at("R171", 7.9, hands_on=True, eyes_on=False, responsive=False).level is L.VISUAL
    assert _at("R171", 8.1, hands_on=True, eyes_on=False,
               responsive=False).level is L.RMF_REQUEST
    assert _at("R171", 14.9, responsive=False).level is L.VISUAL
    assert _at("R171", 15.1, responsive=False).level is L.RMF_REQUEST


def test_r171_warning_resets_when_condition_clears():
    cfg = HmiConfig()
    off = DriverSignals(False, True, 0.0, True)
    on = DriverSignals(True, True, 0.0, True)
    mem, out = HmiMemory(), None
    for _ in range(160):                                  # 16 s hands off -> ACOUSTIC
        out, mem = escalation_step(off, True, mem, cfg, DT)
    assert out.level is L.ACOUSTIC
    out, mem = escalation_step(on, True, mem, cfg, DT)    # hands back on: reset
    assert out.level is L.NONE and mem == HmiMemory()
    assert out.t_hands_off == 0.0 and not out.request_rmf
    for _ in range(51):                                   # re-escalates from zero
        out, mem = escalation_step(off, True, mem, cfg, DT)
    assert out.level is L.VISUAL


def test_no_timers_or_requests_when_not_engaged():
    mem, out = HmiMemory(), None
    sig = DriverSignals(False, False, 0.0, False)
    for _ in range(1000):
        out, mem = escalation_step(sig, False, mem, HmiConfig(), DT)
    assert out.level is L.NONE and out.reason is R.NONE
    assert (out.t_hands_off, out.t_eyes_off, out.t_level) == (0.0, 0.0, 0.0)
    assert not out.request_rmf and not out.request_disengage and not out.hazard_lights
    assert mem == HmiMemory()


# ------------------------------------ R79_B1 ------------------------------------

def test_r79_hands_off_level_boundaries():
    assert _at("R79_B1", 14.9).level is L.NONE
    assert _at("R79_B1", 15.1).level is L.VISUAL
    assert _at("R79_B1", 15.1).reason is R.HANDS_OFF
    assert _at("R79_B1", 29.9).level is L.VISUAL
    assert _at("R79_B1", 30.1).level is L.ACOUSTIC
    assert _at("R79_B1", 59.9).level is L.ACOUSTIC
    assert _at("R79_B1", 59.9).request_disengage is False
    assert _at("R79_B1", 60.1).request_disengage is True


def test_r79_never_requests_rmf_or_hazards_even_late():
    out = _at("R79_B1", 120.0)
    assert out.level is L.ACOUSTIC and out.request_disengage
    assert not out.request_rmf and not out.hazard_lights


def test_r79_ignores_eyes_off():
    out = _at("R79_B1", 40.0, hands_on=True, eyes_on=False)
    assert out.level is L.NONE and out.reason is R.NONE
    assert out.t_eyes_off == pytest.approx(40.0, abs=1e-6)


def test_unknown_profile_rejected():
    with pytest.raises(ValueError):
        escalation_step(DriverSignals(True, True, 0.0, True), True, HmiMemory(),
                        HmiConfig(profile="R171_NOPE"), DT)


# ------------------------------- steering torque -------------------------------

def test_steering_torque_formula_sign_and_saturation():
    cfg = TorqueConfig()
    assert steering_torque(0.1, 0.0, cfg) == pytest.approx(3.1)     # 2 * 0.1 * 15.5
    assert steering_torque(0.0, 0.1, cfg) == pytest.approx(-3.1)
    assert steering_torque(1.0, 0.0, cfg) == cfg.torque_max
    assert steering_torque(0.0, 1.0, cfg) == -cfg.torque_max
    assert steering_torque(0.07, 0.07, cfg) == 0.0


def test_override_boundary_and_reset():
    cfg = TorqueConfig(t_ovr=1.0)
    mem, out = OverrideMemory(), None
    for _ in range(9):                                    # 0.9 s above threshold
        out, mem = override_detect(cfg.t_override, True, mem, cfg, DT)
    assert out.override is False and out.t_over == pytest.approx(0.9)
    for _ in range(2):                                    # 1.1 s -> override
        out, mem = override_detect(cfg.t_override, True, mem, cfg, DT)
    assert out.override is True
    out, mem = override_detect(0.0, True, mem, cfg, DT)    # release is immediate
    assert out.override is False and out.t_over == 0.0


def test_override_below_threshold_does_not_accumulate():
    cfg = TorqueConfig(t_ovr=0.2)
    mem, out = OverrideMemory(), None
    out, mem = override_detect(cfg.t_override, True, mem, cfg, DT)
    assert out.override is False
    out, mem = override_detect(cfg.t_override - 0.01, True, mem, cfg, DT)
    assert out.override is False and out.t_over == 0.0


def test_override_requires_engagement():
    cfg = TorqueConfig()
    out, mem = override_detect(2.0 * cfg.t_override, False, OverrideMemory(t_over=5.0), cfg, DT)
    assert out.override is False and mem == OverrideMemory()


def test_override_threshold_below_r79_force_limit():
    cfg = TorqueConfig()
    assert cfg.wheel_radius == pytest.approx(0.19)
    assert 50.0 * cfg.wheel_radius == pytest.approx(9.5)
    assert cfg.t_override < 9.5
    assert cfg.t_override < 50.0 * cfg.wheel_radius
    assert cfg.t_override / cfg.wheel_radius < 50.0


def test_rmf_deceleration_fits_arbiter_mrm_ramp():
    # Integration contract: request_rmf drives the arbiter's MRM, whose ramp must stay >= -4 m/s^2.
    assert HmiConfig().rmf_decel == pytest.approx(-4.0)
    assert ArbiterConfig().a_mrm >= HmiConfig().rmf_decel
