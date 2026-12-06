"""Tests for P3 Hybrid AI-Control Safety Shield and Shadow Evaluator."""
from __future__ import annotations

import math

import pytest

from adas.safety.shield import (
    ShieldConfig,
    ShieldInput,
    ShadowMetrics,
    shadow_compare,
    shield_step,
)


def test_nominal_passthrough_bit_identical() -> None:
    inp = ShieldInput(
        delta_cmd=0.045,
        a_cmd=1.25,
        v=12.0,
        e_y=0.1,
        kappa=0.01,
        lead_gap=50.0,
    )
    out = shield_step(inp)
    assert out.delta_cmd == inp.delta_cmd
    assert out.a_cmd == inp.a_cmd
    assert out.intervened is False
    assert out.mrm_required is False
    assert out.reason == "OK"


def test_can_fault_triggers_mrm() -> None:
    inp = ShieldInput(
        delta_cmd=0.02,
        a_cmd=1.5,
        v=15.0,
        e_y=0.0,
        kappa=0.0,
        can_healthy=False,
    )
    cfg = ShieldConfig()
    out = shield_step(inp, cfg)
    assert out.intervened is True
    assert out.mrm_required is True
    assert out.reason == "CAN_FAULT"
    assert out.a_cmd <= cfg.mrm_decel


def test_perception_loss_triggers_mrm() -> None:
    inp = ShieldInput(
        delta_cmd=0.0,
        a_cmd=0.5,
        v=10.0,
        e_y=0.0,
        kappa=0.0,
        perception_ok=False,
    )
    cfg = ShieldConfig()
    out = shield_step(inp, cfg)
    assert out.intervened is True
    assert out.mrm_required is True
    assert out.reason == "PERCEPTION_LOSS"
    assert out.a_cmd <= cfg.mrm_decel


def test_rss_stop_margin_car_and_vru() -> None:
    cfg = ShieldConfig()
    # Stationary lead at 18 m, ego at 15 m/s -> needs > 18 m to stop
    car_inp = ShieldInput(
        delta_cmd=0.0,
        a_cmd=1.0,
        v=15.0,
        e_y=0.0,
        kappa=0.0,
        lead_gap=18.0,
        lead_rel_v=-15.0,
        lead_is_vru=False,
    )
    car_out = shield_step(car_inp, cfg)
    assert car_out.intervened is True
    assert car_out.reason == "RSS_STOP_MARGIN"
    assert -cfg.a_brake_max <= car_out.a_cmd < 0.0

    # At 26.0 m: car (req 25.0 m) passes, VRU (+4.0 m -> req 29.0 m) intervenes
    car_ok = shield_step(
        ShieldInput(
            delta_cmd=0.0,
            a_cmd=0.5,
            v=15.0,
            e_y=0.0,
            kappa=0.0,
            lead_gap=26.0,
            lead_rel_v=-15.0,
            lead_is_vru=False,
        ),
        cfg,
    )
    assert car_ok.intervened is False
    assert car_ok.reason == "OK"

    vru_out = shield_step(
        ShieldInput(
            delta_cmd=0.0,
            a_cmd=0.5,
            v=15.0,
            e_y=0.0,
            kappa=0.0,
            lead_gap=26.0,
            lead_rel_v=-15.0,
            lead_is_vru=True,
        ),
        cfg,
    )
    assert vru_out.intervened is True
    assert vru_out.reason == "RSS_STOP_MARGIN"
    assert -cfg.a_brake_max <= vru_out.a_cmd < 0.0


def test_solid_line_left_and_right_clamp() -> None:
    # CARLA signs: e_y > 0 right, delta > 0 right
    right_inp = ShieldInput(
        delta_cmd=0.15,
        a_cmd=0.0,
        v=10.0,
        e_y=0.75,
        kappa=0.0,
        solid_right=True,
    )
    right_out = shield_step(right_inp)
    assert right_out.intervened is True
    assert right_out.reason == "SOLID_LINE"
    assert right_out.delta_cmd <= 0.0

    left_inp = ShieldInput(
        delta_cmd=-0.15,
        a_cmd=0.0,
        v=10.0,
        e_y=-0.75,
        kappa=0.0,
        solid_left=True,
    )
    left_out = shield_step(left_inp)
    assert left_out.intervened is True
    assert left_out.reason == "SOLID_LINE"
    assert left_out.delta_cmd >= 0.0


def test_lateral_accel_cap() -> None:
    # v=20 m/s, kappa=0.02 -> a_lat = 8.0 m/s^2 > 4.5 m/s^2
    inp = ShieldInput(
        delta_cmd=0.05,
        a_cmd=1.0,
        v=20.0,
        e_y=0.0,
        kappa=0.02,
    )
    cfg = ShieldConfig()
    out = shield_step(inp, cfg)
    assert out.intervened is True
    assert out.reason == "LAT_ACCEL"
    assert -cfg.a_brake_max <= out.a_cmd < 0.0


def test_shadow_compare_metrics_and_empty_sets() -> None:
    truth = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
    ai = [(0.0, 1.0), (10.0, 0.0), (50.0, 0.0)]
    m = shadow_compare(truth, ai, match_radius_m=2.5)
    assert isinstance(m, ShadowMetrics)
    assert m.tp == 2
    assert m.fp == 1
    assert m.fn == 1
    assert m.precision == pytest.approx(2.0 / 3.0)
    assert m.recall == pytest.approx(2.0 / 3.0)
    assert m.pos_rmse_m == pytest.approx(math.sqrt(0.5))

    empty = shadow_compare([], [])
    assert math.isnan(empty.precision) and math.isnan(empty.recall) and empty.tp == 0

    no_ai = shadow_compare(truth, [])
    assert (no_ai.fn, math.isnan(no_ai.precision), no_ai.recall) == (3, True, 0.0)

    no_truth = shadow_compare([], ai)
    assert (no_truth.fp, no_truth.precision, math.isnan(no_truth.recall)) == (3, 0.0, True)


def test_shadow_compare_default_radius_tolerates_bias() -> None:
    assert shadow_compare([(0.0, 0.0)], [(3.0, 0.0)]).tp == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"delta_cmd": float("nan")},
        {"v": float("nan")},
        {"a_cmd": float("inf")},
    ],
)
def test_non_finite_input_triggers_invalid_input_mrm(kwargs: dict[str, float]) -> None:
    base = {"delta_cmd": 0.0, "a_cmd": 0.5, "v": 10.0, "e_y": 0.0, "kappa": 0.0}
    base.update(kwargs)
    cfg = ShieldConfig()
    out = shield_step(ShieldInput(**base), cfg)
    assert out.reason == "INVALID_INPUT"
    assert out.intervened is True
    assert out.mrm_required is True
    assert out.delta_cmd == 0.0
    assert out.a_cmd == cfg.mrm_decel
    assert math.isfinite(out.delta_cmd) and math.isfinite(out.a_cmd)

