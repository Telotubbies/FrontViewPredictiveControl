"""Camera lane detector on drawn images, and its wiring into the stack and the CARLA loop."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from adas.carla_bridge import run_carla
from adas.carla_bridge.campaign import build_camera_matrix
from adas.carla_bridge.lane_eye import CAMERA_MODES, LaneEye
from adas.carla_bridge.run_carla import LoopConfig, cam_report, run, run_stack
from adas.core.types import LaneEstimate, VehicleParams
from adas.perception.lane_cam import LaneCamConfig, detect_lane
from adas.tests.test_carla_bridge import _FakeRunSession
from adas.tests.test_pipeline import _rig, _step
from adas.viz.camera_math import intrinsics

CFG = LaneCamConfig()
W, H = 1280, 720


def _image(e_y: float, e_psi: float, kappa: float, paint: bool = True) -> np.ndarray:
    """Grey road with two 15 cm lines, ray-cast per pixel (inverse of the detector's warp)."""
    K = intrinsics(W, H, CFG.fov)
    v, u = np.mgrid[0:H, 0:W].astype(float)
    ray = (v - K[1, 2]) / K[1, 1]
    c, s = np.cos(CFG.pitch), np.sin(CFG.pitch)
    with np.errstate(divide="ignore", invalid="ignore"):
        fwd = CFG.cam_z * (c + s * ray) / (c * ray - s)
        y = (c * fwd - s * CFG.cam_z) * (u - K[0, 2]) / K[0, 0]
    x = fwd + CFG.cam_x
    img = np.full((H, W, 3), 90, np.uint8)
    if paint:
        centre = -e_y - np.tan(e_psi) * x + 0.5 * kappa * x ** 2
        on = (np.abs(np.abs(y - centre) - 1.75) < 0.075) & (fwd > 0) & (fwd < 60)
        img[on] = 230
    return img


@pytest.mark.parametrize("e_y,e_psi,kappa", [(0.0, 0.0, 0.0), (0.4, 0.03, 0.0),
                                             (-0.3, -0.02, 0.01), (0.1, 0.0, -0.02)])
def test_painted_lane_is_recovered_with_the_repo_signs(e_y, e_psi, kappa) -> None:
    est = detect_lane(_image(e_y, e_psi, kappa), 1.0)
    assert est is not None and est.t_meas == 1.0
    assert est.e_y == pytest.approx(e_y, abs=0.08)
    assert est.e_psi == pytest.approx(e_psi, abs=0.015)
    assert est.kappa == pytest.approx(kappa, abs=0.002)
    assert est.width == pytest.approx(3.5, abs=0.1)


def test_no_paint_gives_no_lane_and_a_jump_from_the_track_is_rejected() -> None:
    assert detect_lane(_image(0.0, 0.0, 0.0, paint=False), 0.0) is None
    far = LaneEstimate(1.2, 0.0, 0.0, 3.5, 0.9, 0.0)
    assert detect_lane(_image(0.0, 0.0, 0.0), 0.0, tracked=far) is None


def test_stack_uses_the_camera_lane_instead_of_the_surrogate() -> None:
    obs, mem, setup, cfg = _rig()
    lane = LaneEstimate(-0.7, 0.01, 0.001, 3.5, 0.9, 0.0)
    out, _ = _step(replace(obs, camera=True, lane_cam=lane), mem, setup, cfg)
    assert out.lane.e_y == pytest.approx(-0.7)
    blind, _ = _step(replace(obs, camera=True), mem, setup, cfg)
    assert blind.lane is None                      # no silent fallback to the surrogate sensor
    off, _ = _step(replace(obs, lane_cam=lane), mem, setup, cfg)
    assert off.lane.e_y != pytest.approx(-0.7)


def test_eye_tracks_its_own_measurements_and_reacquires_after_a_gap() -> None:
    img = {1: _image(0.2, 0.0, 0.0), 2: _image(0.0, 0.0, 0.0, paint=False),
           3: _image(-1.0, 0.0, 0.0)}
    rig = SimpleNamespace(take=lambda f: SimpleNamespace(rgb=img[f]))
    eye = LaneEye(rig, VehicleParams())
    assert eye.look(None, 0.0, 10.0, 0.0) is None
    assert eye.look(1, 0.05, 10.0, 0.0).e_y == pytest.approx(0.2, abs=0.08)
    assert eye.look(2, 0.10, 10.0, 0.0) is None
    assert eye.look(3, 0.15, 10.0, 0.0) is None                    # 1.2 m jump
    assert eye.look(3, 0.80, 10.0, 0.0).e_y == pytest.approx(-1.0, abs=0.08)
    assert [r[0] for r in eye.trace] == [0.0, 1.0, 0.0, 0.0, 1.0]


@pytest.mark.parametrize("mode", ["shadow", "control"])
def test_run_logs_the_camera_and_closes_its_rig(monkeypatch, mode) -> None:
    closed = []

    class Rig:
        def __init__(self, sess, cfg) -> None:
            self.image = SimpleNamespace(rgb=_image(0.0, 0.0, 0.0))

        def take(self, frame):
            return self.image

        def close(self):
            closed.append(True)
            return ()

    monkeypatch.setattr(run_carla, "CarlaSession", _FakeRunSession)
    monkeypatch.setattr(run_carla, "SensorRig", Rig)
    monkeypatch.setattr("adas.tests.test_carla_bridge._FakeRunWorld.get_snapshot",
                        lambda self: SimpleNamespace(frame=self.ticks), raising=False)
    cols = run(map_name="Town04_Opt", cfg=LoopConfig(
        seconds=1.0, v_set=10.0, camera=mode, loc="est" if mode == "control" else "gt"))
    assert closed == [True]
    assert len(cols["cam_ok"]) == len(cols["t"]) == 20
    assert cols["cam_ok"][0] == 0.0 and cols["cam_ok"][1:].all()
    assert np.isnan(cols["lane_ey_m"][0]) == (mode == "control")
    assert "lane on 95.0%" in cam_report(cols)


def test_camera_matrix_holds_out_the_tuning_spawns() -> None:
    specs = build_camera_matrix()
    assert {s.camera for s in specs} == {"shadow", "control"}
    tuned = {("Town04_Opt", 0), ("Town04_Opt", 40), ("Town05_Opt", 0), ("Town10HD_Opt", 0)}
    assert not tuned & {(s.map_name, s.spawn_index) for s in specs}
    assert len({s.name for s in specs}) == len(specs)
    with pytest.raises(ValueError, match="camera"):
        LoopConfig(camera="yes")
    with pytest.raises(ValueError, match="needs loc='est'"):      # no map check at a fork
        LoopConfig(camera="control", loc="gt")


def test_only_camera_control_widens_the_localization_noise():
    base, shadow, control = (run_stack(LoopConfig(loc="est", camera=m)) for m in CAMERA_MODES)
    assert base == shadow and base.loc_mode == "est" and base.measure_compute
    assert control.loc.sigma_epsi_meas > base.loc.sigma_epsi_meas
    assert control.loc_monitor.kappa_mismatch > base.loc_monitor.kappa_mismatch
    assert control.cam_gate_ey > 0.0 and base.cam_gate_ey == 0.0


def test_gate_replaces_a_camera_lane_that_contradicts_the_ekf() -> None:
    obs, mem, setup, cfg = _rig("est")
    cfg = replace(cfg, cam_gate_ey=0.5)
    ekf = replace(mem.loc_mem, x=(mem.loc_mem.x[0], 0.1, 0.0, *mem.loc_mem.x[3:]),
                  P=tuple(tuple(1e-4 * (i == j) for j in range(5)) for i in range(5)))
    good, wrong = (LaneEstimate(e, 0.0, 0.0, 3.5, 0.9, 0.0) for e in (0.3, -0.9))
    out, mem = _step(replace(obs, camera=True, lane_cam=good), replace(mem, loc_mem=ekf), setup, cfg)
    assert out.lane is not None and mem.lane_trk.est.e_y == pytest.approx(0.3)
    later = replace(obs, t=0.05, k=1, camera=True, lane_cam=replace(wrong, t_meas=0.05))
    out, after = _step(later, mem, setup, cfg)
    assert out.lane is None and after.lane_trk.est.t_meas == 0.0      # the lane age keeps growing
    assert after.lane_trk.est.e_y == pytest.approx(0.3, abs=0.02)     # short gap: dead reckoning
    _, aged = _step(later, mem, setup, replace(cfg, monitors=replace(cfg.monitors, t_lane=0.04)))
    assert aged.lane_trk.est.e_y == pytest.approx(aged.loc_mem.x[1])
    assert aged.lane_trk.est.t_meas == 0.0
    out, after = _step(later, mem, setup, replace(cfg, cam_gate_ey=0.0))
    assert out.lane.e_y == pytest.approx(-0.9) and after.lane_trk.est.t_meas == 0.05
