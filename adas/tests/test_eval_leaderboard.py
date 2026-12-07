"""P4/P7 evaluation: Leaderboard scoring, route selection, and the opt-in object-source flags."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from adas.carla_bridge import run_carla
from adas.eval import leaderboard as lb
from adas.eval import routes as rt


def _cols(n=400, dt=0.05, v=10.0, **over):
    t = np.arange(n) * dt
    cols = {"t": t, "s": 5.0 + v * t, "v": np.full(n, v), "a": np.zeros(n), "a_y": np.zeros(n),
            "collided": np.zeros(n, bool), "sig_ran_red": np.zeros(n, bool)}
    cols.update(over)
    return cols


def test_clean_run_scores_one():
    s = lb.score_run(_cols(), route_len_m=190.0, end_reason="path_end")
    assert s.completion == 1.0 and s.driving_score == pytest.approx(1.0)
    assert s.comfort_ok and s.red_lights == 0 and s.collisions == 0


def test_partial_completion_and_timeout():
    s = lb.score_run(_cols(), route_len_m=1000.0, end_reason="time")
    assert s.completion == pytest.approx(0.195, abs=0.01) and s.timed_out


def test_collision_penalty_by_kind_and_ego_fault():
    hit = np.zeros(400, bool)
    hit[-1] = True
    s = lb.score_run(_cols(collided=hit), 190.0, "collision", kind="pedestrian")
    assert s.driving_score == pytest.approx(s.completion * 0.50)
    assert s.collisions == 1 and s.ego_collisions == 1
    slow = lb.score_run(_cols(v=0.0, collided=hit), 190.0, "collision")
    assert slow.ego_collisions == 0          # standing still: not ego-caused


def test_red_light_counts_rising_edges_and_penalty():
    red = np.zeros(400, bool)
    red[10:20] = True
    red[100:105] = True
    s = lb.score_run(_cols(sig_ran_red=red), 190.0, "path_end")
    assert s.red_lights == 2
    assert s.driving_score == pytest.approx(0.70 ** 2)


def test_comfort_jerk_fraction():
    a = 3.0 * np.sign(np.sin(2 * np.pi * np.arange(400) * 0.05))   # 6 m/s^2 steps every 0.5 s
    s = lb.score_run(_cols(a=a), 190.0, "path_end")
    assert not s.comfort_ok and s.jerk_p95 > 2.5


def test_aggregate_and_exits():
    ok = lb.score_run(_cols(), 190.0, "path_end")
    agg = lb.aggregate([ok, ok])
    assert agg["driving_score"] == pytest.approx(1.0) and agg["red_lights"] == 0
    p4 = lb.p4_exits(agg)
    assert all(v == "PASS" for v in p4.values())
    assert lb.p7_exit(0.8, 1.0) == "PASS" and lb.p7_exit(0.79, 1.0) == "MISS"


def test_walk_stats_counts_turn_and_junction():
    wps = [SimpleNamespace(is_junction=j, yaw=y) for j, y in
           [(False, 0.0), (True, 20.0), (True, 70.0), (False, 90.0)]]
    st = rt.walk_stats([(w.is_junction, w.yaw) for w in wps])
    assert st["junction"] and st["turn_deg"] == pytest.approx(90.0)


def test_route_selection_excludes_holdout_and_is_deterministic():
    cands = [{"spawn": i, "length_m": 400.0, "junction": True, "turn_deg": 80.0} for i in range(40)]
    a = rt.pick("Town03_Opt", cands, 6, holdout={10}, seed=1)
    b = rt.pick("Town03_Opt", cands, 6, holdout={10}, seed=1)
    assert a == b and len(a) == 6 and 10 not in {c["spawn"] for c in a}


def test_route_suite_has_holdouts_flagged():
    assert rt.HOLDOUT == {"Town03_Opt": 10, "Town04_Opt": 60, "Town05_Opt": 20, "Town10HD_Opt": 20}


def test_flags_off_identity():
    a = run_carla.parse_args([])
    assert a.object_source == "truth" and a.cam_drop_every == 0 and a.path_length == 0.0
    cfg = run_carla.LoopConfig()
    assert cfg.object_source == "truth" and cfg.cam_drop_every == 0 and cfg.path_length == 0.0


def test_ai_source_needs_twin_camera_and_model():
    with pytest.raises(ValueError):
        run_carla.LoopConfig(object_source="ai")
    with pytest.raises(ValueError):            # M2: legacy tracker passes unconfirmed tracks
        run_carla.LoopConfig(object_source="ai", twin=True, camera="shadow", ai_model="m.pt")
    run_carla.LoopConfig(object_source="ai", twin=True, camera="shadow", ai_model="m.pt",
                         imm_tracker=True)
    with pytest.raises(ValueError):
        run_carla.LoopConfig(object_source="bogus")


def test_actors_from_tracks_maps_into_path_frame():
    tr = SimpleNamespace(track_id=3, cls=SimpleNamespace(value="pedestrian"), x=10.0, y=2.0,
                         vx=3.0, vy=4.0, width=0.6, length=0.6)
    car = SimpleNamespace(track_id=4, cls=SimpleNamespace(value="car"), x=0.0, y=0.0,
                          vx=1.0, vy=0.0, width=1.9, length=4.5)
    light = SimpleNamespace(track_id=5, cls=SimpleNamespace(value="traffic_light"), x=0.0, y=0.0,
                            vx=0.0, vy=0.0, width=0.3, length=0.3)
    acts = run_carla.actors_from_tracks((tr, car, light), lambda x, y: (x + 100.0, y))
    assert len(acts) == 2
    p = acts[0]
    assert p.kind.value == "pedestrian" and p.s_rear == pytest.approx(110.0 - 0.3)
    assert p.l == 2.0 and p.v == pytest.approx(5.0)
    assert acts[1].kind.value == "vehicle" and math.isclose(acts[1].s_rear, 100.0 - 2.25)


def test_missing_run_scores_zero_and_is_reported(tmp_path):
    routes = [{"id": "r1", "length_m": 190.0, "holdout": False},
              {"id": "r2", "length_m": 190.0, "holdout": False}]
    d = tmp_path / "A" / "r1"
    d.mkdir(parents=True)
    cols = _cols()
    np.savez(d / "run.npz", **cols)
    (d / "run.meta.json").write_text('{"end_reason": ["path_end"]}')
    rows = lb.load_scores(routes, tmp_path, "A")
    assert [r["id"] for r, _ in rows] == ["r1", "r2"]       # r2 has no run.npz: kept, scored 0
    g = lb.aggregate([s for _, s in rows])
    assert g["n_failed"] == 1 and g["completion"] == pytest.approx(0.5)
    assert g["driving_score"] == pytest.approx(0.5)


def test_cam_drop_every_must_exceed_burst():
    for n in (1, run_carla.CAM_DROP_BURST):
        with pytest.raises(ValueError):
            run_carla.LoopConfig(cam_drop_every=n)
    run_carla.LoopConfig(cam_drop_every=run_carla.CAM_DROP_BURST + 1)


def test_config_r_is_sensor_only_and_f_is_not():
    from pathlib import Path
    route = {"town": "Town01_Opt", "spawn": 42, "length_m": 900.0}
    r = lb.run_cmd(route, "R", Path("o"), "h", 1)
    assert "--sensor-only" in r and "--ai-model" not in r
    assert "--sensor-only" not in lb.run_cmd(route, "F", Path("o"), "h", 1)
    assert "--sensor-only" not in lb.run_cmd(route, "A", Path("o"), "h", 1)
