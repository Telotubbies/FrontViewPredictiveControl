import numpy as np

from adas.perception.ground import GROUND, OBSTACLE, classify, drivable_mask, fit_ground_ransac


def tilted_cloud(seed=1):
    rng = np.random.default_rng(seed)
    n = np.array([0.1, -0.05, 1.0])
    n /= np.linalg.norm(n)
    xy = rng.uniform([2, -8], [40, 8], size=(1400, 2))
    z = (-0.3 - n[0] * xy[:, 0] - n[1] * xy[:, 1]) / n[2] + rng.normal(0, 0.01, 1400)
    pts = np.c_[xy, z]
    out = np.c_[rng.uniform([2, -8], [40, 8], (600, 2)), rng.uniform(-1, 3, 600)]
    return np.vstack([pts, out]), n          # 30 % outliers


def test_tilted_plane_normal_within_1deg_with_30pct_outliers():
    pts, n = tilted_cloud()
    (nh, _), inl = fit_ground_ransac(pts, iters=200, thresh=0.05, seed=0)
    assert np.degrees(np.arccos(np.clip(nh @ n, -1, 1))) < 1.0
    assert inl[:1400].mean() > 0.9


def test_deterministic_for_seed():
    pts, _ = tilted_cloud()
    a = fit_ground_ransac(pts, seed=3)[0]
    b = fit_ground_ransac(pts, seed=3)[0]
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_half_metre_block_is_obstacle():
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform([2, -5], [30, 5], (2000, 2)), rng.normal(0, 0.01, 2000)]
    block = np.c_[rng.uniform([10, -1], [11, 1], (200, 2)), rng.uniform(0.3, 0.5, 200)]
    pts = np.vstack([ground, block])
    plane, _ = fit_ground_ransac(pts, seed=0)
    lab = classify(pts, plane)
    assert (lab[2000:] == OBSTACLE).all() and (lab[:2000] == GROUND).all()


def test_drivable_excludes_object_masks():
    pts = np.array([[5.0, 0, 0], [6.0, 0, 0], [7.0, 0, 0.5]])
    uv = np.array([[0, 0], [1, 0], [2, 0]])
    m = np.zeros((1, 3), bool)
    m[0, 1] = True
    free = drivable_mask(pts, (np.array([0, 0, 1.0]), 0.0), uv, [m])
    assert free.tolist() == [True, False, False]
