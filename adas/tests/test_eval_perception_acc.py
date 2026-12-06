"""Metric functions of adas.eval.perception_acc on synthetic data."""
import math

import numpy as np
import pytest

from adas.eval import perception_acc as pa
from adas.perception.occupancy import OccConfig


def test_iou_and_match_greedy():
    assert pa.iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert pa.iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert pa.iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    pairs = pa.match_2d([(0, 0, 10, 10), (100, 100, 110, 110)], [(1, 1, 11, 11), (50, 50, 60, 60)])
    assert pairs == [(0, 0)]


def test_recall_counts_unmatched_truth():
    truth = [(0, 0, 10, 10), (50, 50, 60, 60)]
    hits, n = pa.recall_2d([(0, 0, 10, 10)], truth)
    assert (hits, n) == (1, 2)
    assert pa.recall_2d([], []) == (0, 0)


def test_box_corners_to_2d_box_and_behind_camera():
    K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    corners = np.array([[-1, -1, 10], [1, -1, 10], [-1, 1, 10], [1, 1, 10]], float)  # optical
    assert pa.box2d_from_optical(corners, K, 100, 100) == pytest.approx((40, 40, 60, 60))
    corners[0, 2] = -1.0
    assert pa.box2d_from_optical(corners, K, 100, 100) is None


def test_bev_rmse():
    assert pa.bev_rmse([(3.0, 4.0)]) == pytest.approx(5.0)
    assert pa.bev_rmse([(0, 0), (0, 2)]) == pytest.approx(math.sqrt(2))
    assert math.isnan(pa.bev_rmse([]))


def test_fit_inverse_depth_recovers_affine_disparity():
    z = np.linspace(4, 20, 200)
    disp = 3.0 / z + 0.2
    a, b = pa.fit_inverse_depth(disp, z)
    assert (a, b) == pytest.approx((3.0, 0.2))
    full = pa.disp_to_depth(np.array([3.0 / 30 + 0.2]), a, b)
    assert full[0] == pytest.approx(30.0)
    assert np.isfinite(pa.disp_to_depth(np.array([0.0]), a, b)).all()   # below b: capped, not inf


def test_ground_range_matches_pinhole():
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    v = np.array([260.0, 300.0])
    z = pa.ground_zdepth(v, K, cam_z=1.6)
    assert z == pytest.approx(1.6 * 500.0 / (v - 240))
    assert np.isnan(pa.ground_zdepth(np.array([200.0]), K, 1.6)[0])      # above horizon


def test_lane_boundaries_from_estimate_roundtrip():
    # straight lane 3.5 m wide, ego 0.5 m right of centre: boundaries at y = -0.5 -+ 1.75 -> ... y right>0
    left, right = pa.lane_boundaries_at(e_y=0.5, e_psi=0.0, kappa=0.0, width=3.5, x=30.0)
    assert (left, right) == pytest.approx((-0.5 - 1.75, -0.5 + 1.75))


def test_interp_boundary_and_lane_error():
    pts = np.stack([np.arange(0, 60.0), np.full(60, 1.75)], axis=1)
    assert pa.boundary_y_at(pts, 30.0) == pytest.approx(1.75)
    assert math.isnan(pa.boundary_y_at(pts, 90.0))
    assert pa.lane_error((-1.6, 1.8), (-1.75, 1.75)) == pytest.approx((0.15 + 0.05) / 2)


def test_rasterize_boxes_marks_footprint():
    cfg = OccConfig()
    occ = pa.rasterize_boxes(cfg, [(10.0, 0.0, 4.0, 2.0, 0.0)])          # x, y, length, width, yaw
    nx, ny = cfg.shape
    i = int((10.0 - cfg.x_min) / cfg.res)
    j = int((0.0 - cfg.y_min) / cfg.res)
    assert occ[i, j] and occ.sum() > 150 and not occ[i + 20, j]


def test_ego_world_roundtrip():
    p = pa.world_to_ego(np.array([[12.0, 5.0]]), (10.0, 4.0), math.radians(90))
    assert p[0] == pytest.approx((1.0, -2.0))      # ego faces +y(world); world +x is its left
    assert pa.ego_to_world(p, (10.0, 4.0), math.radians(90))[0] == pytest.approx((12.0, 5.0))


def test_verdict_and_not_implemented():
    assert pa.verdict(0.85, 0.8, higher_better=True) == "PASS"
    assert pa.verdict(0.79, 0.8, higher_better=True) == "MISS"
    assert pa.verdict(0.15, 0.15, higher_better=False) == "PASS"
    assert pa.verdict(1.0, 1.0, strict=True, higher_better=False) == "MISS"   # "< 1 %"
    assert pa.verdict(float("nan"), 0.8) == "NO-DATA"


def test_acc_auto_resume_stop_go():
    from dataclasses import replace
    from adas.features.acc import AccConfig, AccMemory, AccMode, acc_step

    def run(cfg, gap, n=15, v_lead=0.0):
        mem = AccMemory(AccMode.STOP_GO)
        for _ in range(n):
            out, mem = acc_step(True, False, gap, 0.0, v_lead, False, mem, cfg)
        return out.mode

    base = AccConfig()
    assert run(base, 30.0) is AccMode.STOP_GO                    # stuck without the flag
    on = replace(base, auto_resume=True)
    assert run(on, 30.0) is AccMode.FOLLOW                       # lead gone -> resumes
    assert run(on, 4.2) is AccMode.STOP_GO                       # small gap -> held
    assert run(on, 4.2, v_lead=2.0) is AccMode.FOLLOW            # lead pulling away
    assert run(on, 30.0, n=5) is AccMode.STOP_GO                 # dwell not yet met
