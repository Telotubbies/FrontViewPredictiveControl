import numpy as np

from adas.perception.occupancy import (FREE, OCCUPIED, UNKNOWN, OccConfig, cell_state,
                                       corridor_false_free_rate, decay, new_grid, update, warp)

PT = np.array([[10.05, 0.05]])


def test_grid_is_200_by_100():
    assert new_grid().logodds.shape == (200, 100)


def test_repeated_hits_become_occupied_and_input_unchanged():
    g0 = new_grid()
    g = g0
    for _ in range(3):
        g = update(g, [], PT)
    assert (cell_state(g) == OCCUPIED).sum() == 1
    assert not g0.logodds.any()


def test_free_stays_free_and_unseen_unknown():
    g = new_grid()
    for _ in range(5):
        g = update(g, PT, [])
    s = cell_state(g)
    assert (s == FREE).sum() == 1 and (s == UNKNOWN).sum() == s.size - 1


def test_clamp_and_decay():
    g = new_grid()
    for _ in range(50):
        g = update(g, [], PT)
    assert g.logodds.max() == 5.0
    assert decay(g, 0.5).logodds.max() == 2.5


def test_points_outside_grid_ignored_and_occ_wins():
    g = update(new_grid(), [[1000.0, 0.0], PT[0]], [[10.05, 0.05], [-99, 0]])
    assert g.logodds.max() > 0 and g.logodds.min() == 0


def test_warp_whole_cells_is_exact():
    g = new_grid()
    for _ in range(3):
        g = update(g, [], PT)
    # ego advances 1.0 m (5 cells): the obstacle must now be 1.0 m closer
    w = warp(g, 1.0, 0.0, 0.0)
    assert np.array_equal(w.logodds[:-5], g.logodds[5:]) and not w.logodds[-5:].any()
    w2 = warp(g, 0.0, -0.4, 0.0)
    assert np.array_equal(w2.logodds[:, 2:], g.logodds[:, :-2])


def test_corridor_false_free_rate():
    cfg = OccConfig()
    g = new_grid(cfg)
    for _ in range(5):
        g = update(g, [[10.05, 0.05], [10.25, 0.05]], [])
    truth = np.zeros(g.logodds.shape, bool)
    truth[100:102, 50] = True            # x 10.0..10.4 at y 0.0..0.2: both cells seen free
    truth[120, 50] = True                # unseen -> unknown, not false-free
    assert corridor_false_free_rate(g, truth, (5, 20, -2, 2)) == 2 / 3
    assert corridor_false_free_rate(g, truth, (25, 28, -2, 2)) == 0.0
