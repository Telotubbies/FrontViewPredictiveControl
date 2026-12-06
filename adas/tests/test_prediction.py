"""Prediction tests."""
from __future__ import annotations

import numpy as np

from adas.perception.ai_detector import ObjClass
from adas.perception.imm import TrackOut
from adas.prediction.predict import ade_fde, id_switches, predict

LANE_W = 3.5
XS = np.linspace(-20, 200, 111)
LANES = [np.stack([XS, np.full_like(XS, y)], 1) for y in (0.0, LANE_W, -LANE_W)]


def car(x, y, vx, vy, cls=ObjClass.CAR):
    return TrackOut(1, cls, x, y, vx, vy, 1.9, 4.5, .9, 10, 0)


def test_centred_car_follows_lane_ade_small():
    modes = predict(car(0, 0.1, 10, 0), LANES)
    lane = max(modes, key=lambda m: m.prob)
    truth = np.stack([10 * lane.t, np.zeros_like(lane.t)], 1)
    assert lane.kind == "lane" and lane.prob > 0.8
    assert ade_fde(lane, truth)[0] < 0.3


def test_drift_raises_adjacent_lane_probability():
    # adjacent-lane mode = lane mode ending near y=3.5
    def adj(y, vy):
        for m in predict(car(0, y, 10, vy), LANES):
            if m.kind == "lane" and abs(m.xy[-1, 1] - LANE_W) < 0.3:
                return m.prob
        return 0.0
    assert adj(1.2, 0.8) > adj(0.0, 0.0)


def test_probs_sum_one_no_nan():
    for tr in (car(0, 0.5, 10, 0.5), car(0, 0, 0, 0), car(5, 5, 3, 1, ObjClass.PEDESTRIAN)):
        modes = predict(tr, LANES, k=3)
        assert abs(sum(m.prob for m in modes) - 1.0) < 1e-9
        assert all(np.isfinite(m.xy).all() for m in modes)
    assert len(predict(car(0, 0, 10, 0), [], k=3)) == 1


def test_idm_slows_behind_lead():
    free = predict(car(0, 0, 10, 0), LANES)[0].xy[-1, 0]
    slow = predict(car(0, 0, 10, 0), LANES, lead=(15.0, 3.0))[0].xy[-1, 0]
    assert slow < free


def test_metrics():
    assert ade_fde(np.zeros((3, 2)), np.array([[0, 1.], [0, 1], [0, 3]])) == (5 / 3, 3.0)
    frames = [{"a": 1, "b": 2}, {"a": 1, "b": 2}, {"a": 3, "b": 2}]
    assert id_switches(frames, 50.0) == 2.0
