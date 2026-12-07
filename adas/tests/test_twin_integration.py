"""End-to-end Digital Twin integration tests: ECU -> AI -> Shield -> RViz panels."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

_ROS_DIR = str(Path(__file__).resolve().parents[1] / "ros")
if _ROS_DIR not in sys.path:
    sys.path.insert(0, _ROS_DIR)

import twin_panels  # noqa: E402

from adas.canbus import CanFaultConfig  # noqa: E402
from adas.perception.ai_detector import ObjClass, PerceivedObj3D  # noqa: E402
from adas.sim.twin_hook import TwinConfig, twin_init, twin_step  # noqa: E402


def test_twin_end_to_end_nominal_vru_and_can_fault() -> None:
    cfg = TwinConfig(
        enabled=True,
        can_fault=CanFaultConfig(drop_every=7, corrupt_crc_at=(12,), latency_s=0.008),
    )
    state = twin_init(cfg)
    dt = 0.05
    last_payload: dict[str, object] = {}
    saw_vru_intervention = False
    saw_can_fault_mrm = False

    for tick in range(20):
        t = tick * dt
        vru_x = 12.0 if tick >= 4 else 40.0
        ai_objs = (
            PerceivedObj3D(ObjClass.PEDESTRIAN, vru_x, 0.2, 0.0, 0.6, 0.6, 0.92),
            PerceivedObj3D(ObjClass.CAR, 25.0, 0.0, 0.0, 1.9, 4.5, 0.88),
        )
        truth_xy = ((vru_x, 0.2), (25.0, 0.0))
        lead_gap = vru_x if tick >= 4 else math.nan

        state, payload = twin_step(
            state,
            t=t,
            dt=dt,
            delta_cmd=0.02,
            a_cmd=0.5,
            v=10.0,
            e_y=0.0,
            kappa=0.0,
            lead_gap=lead_gap,
            lead_rel_v=-10.0,
            lead_is_vru=(tick >= 4),
            truth_xy=truth_xy,
            ai_objs=ai_objs,
            ai_latency_ms=14.5,
            cfg=cfg,
        )
        last_payload = payload

        # Strict JSON serialization without NaN/Inf
        dumped = json.dumps(payload, allow_nan=False)
        assert isinstance(dumped, str) and len(dumped) > 0

        sh = payload["shield"]
        assert isinstance(sh, dict)
        if tick == 4 and sh["reason"] == "RSS_STOP_MARGIN":
            saw_vru_intervention = True
        if sh["reason"] == "CAN_FAULT" and sh["mrm_required"]:
            saw_can_fault_mrm = True

    assert state.tick == 20
    assert saw_vru_intervention is True
    assert saw_can_fault_mrm is True
    assert state.can.drop_count >= 2
    assert state.can.crc_err_count == 1

    # Feed directly into RViz2 twin panels (also include simulator truth objects key)
    panel_header = dict(last_payload)
    panel_header["objects"] = [{"vru": True}, {"vru": False}]
    im_can = twin_panels.draw_can_ecu(panel_header)
    im_cmp = twin_panels.draw_perception_cmp(panel_header)
    assert im_can.size == (460, 260) and im_can.mode == "RGB"
    assert im_cmp.size == (460, 260) and im_cmp.mode == "RGB"
    assert im_can.getextrema() != ((0, 0), (0, 0), (0, 0))
    assert im_cmp.getextrema() != ((0, 0), (0, 0), (0, 0))


def test_build_header_twin_opt_in_and_strict_json() -> None:
    from adas.road.tracks import straight
    from adas.viz.live_link import build_header

    path = straight(length=100.0)
    row = {"t": 0.5, "s": 10.0, "e_y": 0.0, "v": 10.0, "actors": ()}
    ego = (10.0, 0.0, 0.0, 0.0)

    base = build_header(0, row, ego, path, twin=None)
    for k in ("can", "shield", "ai_perception", "ai_objects"):
        assert k not in base

    state = twin_init(TwinConfig(enabled=True))
    _, payload = twin_step(
        state,
        t=0.5,
        dt=0.05,
        delta_cmd=0.0,
        a_cmd=0.0,
        v=10.0,
        e_y=0.0,
        kappa=0.0,
    )
    with_twin = build_header(0, row, ego, path, twin=payload)
    for k in ("can", "shield", "ai_perception", "ai_objects"):
        assert k in with_twin
        assert with_twin[k] == payload[k]
    for k, v in base.items():
        assert with_twin[k] == v

    dumped = json.dumps(with_twin, allow_nan=False)
    assert isinstance(dumped, str)


def test_run_carla_cli_twin_flags_and_defaults() -> None:
    from adas.carla_bridge.run_carla import LoopConfig, parse_args

    default_cfg = LoopConfig()
    assert default_cfg.twin is False
    assert default_cfg.ai_backend == "auto"
    assert default_cfg.ai_model == ""
    assert default_cfg.can_drop_every == 0

    d_args = parse_args([])
    assert d_args.twin is False
    assert d_args.ai_backend == "auto"
    assert d_args.ai_model == ""
    assert d_args.can_drop_every == 0

    p_args = parse_args([
        "--twin",
        "--ai-backend", "onnx",
        "--ai-model", "yolo.onnx",
        "--can-drop-every", "5",
    ])
    assert p_args.twin is True
    assert p_args.ai_backend == "onnx"
    assert p_args.ai_model == "yolo.onnx"
    assert p_args.can_drop_every == 5


def test_traffic_light_excluded_from_shadow_and_active_backend() -> None:
    state = twin_init(TwinConfig(enabled=True))
    ai_objs = (
        PerceivedObj3D(ObjClass.CAR, 20.0, 0.0, 0.0, 1.9, 4.5, 0.9),
        PerceivedObj3D(ObjClass.TRAFFIC_LIGHT, 35.0, 2.0, 4.0, 0.5, 0.5, 0.95, light_color="RED"),
    )
    truth_xy = ((20.0, 0.0),)
    _, payload = twin_step(
        state,
        t=0.0,
        dt=0.05,
        delta_cmd=0.0,
        a_cmd=0.0,
        v=10.0,
        e_y=0.0,
        kappa=0.0,
        truth_xy=truth_xy,
        ai_objs=ai_objs,
        active_backend="stub",
        cfg=TwinConfig(enabled=True),
    )
    ai_perc = payload["ai_perception"]
    assert ai_perc["backend"] == "stub"
    assert ai_perc["light_color"] == "RED"
    shadow = ai_perc["shadow"]
    assert shadow["tp"] == 1
    assert shadow["fp"] == 0
    assert shadow["fn"] == 0
    assert shadow["precision"] == 1.0
    assert shadow["recall"] == 1.0
    assert [o["cls"] for o in payload["ai_objects"]] == ["car"]   # the light is not a box


def test_panel_count_follows_drawn_tracks_on_skipped_frames() -> None:
    cfg = TwinConfig(enabled=True)
    kw = dict(dt=0.05, delta_cmd=0.0, a_cmd=0.0, v=10.0, e_y=0.0, kappa=0.0,
              truth_xy=((20.0, 0.0),), active_backend="stub", cfg=cfg)
    state, _ = twin_step(twin_init(cfg), t=0.0,
                         ai_objs=(PerceivedObj3D(ObjClass.CAR, 20.0, 0.0, 0.0, 1.9, 4.5, 0.9),), **kw)
    _, payload = twin_step(state, t=0.05, ai_objs=(), **kw)   # detector skipped this frame
    ai_perc = payload["ai_perception"]
    assert ai_perc["objects_count"] == len(payload["ai_objects"])
    assert ai_perc["objects_count"] >= 1   # the coasting track is still drawn and counted


def _fake_obs(actors=(), v=15.0):
    from types import SimpleNamespace as NS
    truth = NS(rear=NS(e_y=0.0, kappa=0.0))    # same shape as the real WorldObs.truth
    return (NS(t=0.0, v=v, truth=truth, solid_left=False, solid_right=False, actors=actors),
            NS(cmd=NS(delta=0.0, accel=0.5)))


def _actor(s_rear=48.0):
    from adas.core.types import ObjectKind
    from adas.sim.sensors import ActorTruth
    return ActorTruth(1, s_rear, 0.0, 0.0, 0.0, 4.0, 1.8, ObjectKind.VEHICLE)


def test_shadow_same_frame_matches() -> None:
    from adas.sim.twin_hook import twin_carla_init, twin_carla_tick
    cfg, state = twin_carla_init("stub")
    obs, out = _fake_obs((_actor(),))
    ai = (PerceivedObj3D(ObjClass.CAR, 700.0, 300.0, 0.0, 1.9, 4.5, 0.9),)  # world x/y, not Frenet
    _, payload = twin_carla_tick(state, cfg, obs, out, 0.05, ai_objs=ai, active_backend="stub",
                                 to_path=lambda x, y: (50.3, 0.1))
    sh = payload["ai_perception"]["shadow"]
    assert (sh["tp"], sh["fp"], sh["fn"]) == (1, 0, 0)


def test_shadow_none_without_path_map() -> None:
    from adas.sim.twin_hook import twin_carla_init, twin_carla_tick
    cfg, state = twin_carla_init("stub")
    obs, out = _fake_obs((_actor(),))
    ai = (PerceivedObj3D(ObjClass.CAR, 50.0, 0.0, 0.0, 1.9, 4.5, 0.9),)
    _, payload = twin_carla_tick(state, cfg, obs, out, 0.05, ai_objs=ai, active_backend="stub")
    assert "shadow" not in payload["ai_perception"]


def test_ai_off_payload_has_no_shadow() -> None:
    from adas.sim.twin_hook import twin_carla_init, twin_carla_tick
    cfg, state = twin_carla_init("auto")
    obs, out = _fake_obs((_actor(),))
    _, payload = twin_carla_tick(state, cfg, obs, out, 0.05)
    assert payload["ai_perception"] == {"backend": "off"}


def test_twin_tick_rss_fires_on_close_lead() -> None:
    from adas.sim.twin_hook import twin_carla_init, twin_carla_tick
    cfg, state = twin_carla_init("auto")
    obs, out = _fake_obs((_actor(),), v=15.0)
    _, payload = twin_carla_tick(state, cfg, obs, out, 0.05, lead_gap=5.0, lead_rel_v=-15.0)
    assert payload["shield"]["reason"] == "RSS_STOP_MARGIN"


def test_ai_enabled_flag_and_stub_backend_name() -> None:
    from adas.sim.twin_hook import twin_carla_init, twin_carla_tick
    cfg, state = twin_carla_init("onnx", "m.onnx")
    obs, out = _fake_obs((_actor(),))
    _, p = twin_carla_tick(state, cfg, obs, out, 0.05, ai_enabled=True)
    assert p["ai_perception"]["backend"] == "stub"     # not the requested "onnx"
    _, p = twin_carla_tick(state, cfg, obs, out, 0.05, ai_enabled=False)
    assert p["ai_perception"] == {"backend": "off"}


def test_match_radius_configurable() -> None:
    assert TwinConfig().match_radius_m == 3.5


def test_twin_ai_detector_fault_degrades_not_crashes(monkeypatch) -> None:
    from types import SimpleNamespace as NS
    import numpy as np
    import adas.perception.ai_detector as ai
    from adas.carla_bridge import run_carla

    def boom(*_a, **_k):
        raise ValueError("ONNX output shape (1, 84, 8400) is not (N, 6)")
    monkeypatch.setattr(ai, "detect_frame", boom)
    img = NS(rgb=np.zeros((4, 6, 3), np.uint8), lidar=np.zeros((2, 4)),
             lidar_to_world=np.eye(4), cam_to_world=np.eye(4))
    eye = NS(rig=NS(take=lambda _f: img))
    cfg = NS(ai_model="m.onnx", ai_backend="onnx")
    assert run_carla._twin_ai(cfg, eye, 7) == ((), 0.0, "error")
