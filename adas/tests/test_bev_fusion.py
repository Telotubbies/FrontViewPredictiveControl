import math

import numpy as np

from adas.perception.bev_fusion import FREE, OCC, BevGrid


def _scan_with_box(x0=20.0):
    rng = np.random.default_rng(0)
    ang = np.linspace(-0.6, 0.6, 600)
    ground = np.column_stack([np.outer(np.arange(4.0, 60.0, 1.0), np.cos(ang)).ravel(),
                              np.outer(np.arange(4.0, 60.0, 1.0), np.sin(ang)).ravel(), np.zeros(56 * 600)])
    box = np.column_stack([rng.uniform(x0, x0 + 4.0, 400), rng.uniform(-0.9, 0.9, 400), rng.uniform(0.3, 1.5, 400)])
    return np.concatenate([ground, box])


def test_free_and_occupied_cells_and_corridor_distance():
    g = BevGrid()
    st = g.update(_scan_with_box(), 0.0)
    assert (st == OCC).sum() > 5 and (st == FREE).sum() > 100
    d, lat = g.free_distance(np.array([[0.0, 0.0], [60.0, 0.0]]), 1.0)
    assert 18.5 < d < 21.0 and lat < 1.0
    # an empty corridor to the side reports nothing
    d2, _ = g.free_distance(np.array([[0.0, 8.0], [60.0, 8.0]]), 1.0)
    assert math.isnan(d2)


def test_boxes_and_radar_mark_occupied():
    g = BevGrid()
    st = g.update(np.zeros((0, 3)), 0.0, boxes=np.array([[30.0, 0.0, -1.0, 4.5, 1.9, 1.5, 0.0]]),
                  radar=np.array([[50.0, 3.0]]))
    assert st[int((30 + 10) / 0.5), int((0 + 20) / 0.5)] == OCC
    assert st[int((50 + 10) / 0.5), int((3 + 20) / 0.5)] == OCC
