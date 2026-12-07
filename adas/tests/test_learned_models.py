import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_trajectory_net_shapes_and_cv_residual():
    from adas.prediction.learned import H, K, T, build_net, encode
    hist = np.column_stack([np.arange(H) * 1.0, np.zeros(H)])           # 10 m/s along +x
    lane = np.column_stack([np.linspace(-5, 100, 50), np.zeros(50)])
    h, la, k, R, o = encode(hist, 0.0, [lane], 0)
    assert h.shape == (H, 5) and la.shape[2] == 2
    net = build_net().eval()
    with torch.no_grad():
        tr, lg = net(torch.from_numpy(h)[None], torch.from_numpy(la)[None], torch.tensor([k]))
    assert tr.shape == (1, K, T, 2) and lg.shape == (1, K)
    assert float(tr[0, 0, -1, 0]) > 20.0            # the CV residual: 10 m/s * 4 s ahead


def test_pointpillars_voxelize_and_boxes_roundtrip():
    from adas.perception.pointpillars import (carla_boxes_to_kitti, kitti_boxes_to_carla, voxelize)
    pts = torch.tensor(np.random.default_rng(0).uniform([1, -10, -2, 0], [60, 10, 1, 1], (3000, 4)), dtype=torch.float32)
    v, c, n = voxelize(pts)
    assert v.shape[1:] == (32, 4) and len(c) == len(n) and int(n.max()) <= 32
    b = np.array([[10.0, 2.0, 0.0, 4.5, 1.9, 1.6, 0.3]], np.float32)
    assert np.allclose(kitti_boxes_to_carla(carla_boxes_to_kitti(b)), b, atol=1e-5)


def test_lattice_predictor_returns_obstacle_modes(tmp_path):
    from adas.core.types import ObjectKind
    from adas.prediction.learned import K, LatticePredictor, LearnedPredictor, build_net
    from adas.road.path import Path
    from adas.sim.sensors import ActorTruth
    w = tmp_path / "w.pth"
    torch.save(build_net().state_dict(), w)
    path = Path.from_curvature(lambda s: 0.0, 300.0)
    lp = LatticePredictor(path, LearnedPredictor(str(w), device="cpu"))
    a = ActorTruth(1, 40.0, 0.0, 5.0, 0.0, 4.5, 1.9, ObjectKind.VEHICLE)
    obs = lp((a,))
    assert len(obs) == 1 and len(obs[0].modes) == K and len(obs[0].modes[0].s) == 41
