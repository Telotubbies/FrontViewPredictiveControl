"""--pjso: the lattice speed / lateral references come from the piecewise-jerk QPs."""
import numpy as np

from adas.carla_bridge.run_carla import parse_args, with_extra_flags
from adas.planning.lattice import LatticeConfig, ObsMode, Obstacle, State0
from adas.planning.lattice import plan as lattice_plan
from adas.sim.pipeline import StackConfig, lattice_refs


def _best():
    grid = np.array([0.0, 5.0])
    ob = Obstacle((ObsMode(grid, 30.0 + 0 * grid, 0.0 * grid, 2.25, 0.95),))   # stopped car ahead
    r = lattice_plan(State0(0.0, 10.0, 0.0, 0.0, 0.0, 0.0), 12.0, 0.0, [ob], LatticeConfig())
    assert r.best is not None
    return r.best


def test_pjso_off_is_the_raw_interpolation():
    b = _best()
    assert lattice_refs(b, False) == (float(np.interp(1.0, b.t, b.v)), float(np.interp(0.5, b.t, b.l)))


def test_pjso_on_returns_finite_close_references():
    b = _best()
    v0, l0 = lattice_refs(b, False)
    v1, l1 = lattice_refs(b, True)
    assert np.isfinite(v1) and np.isfinite(l1)
    assert abs(v1 - v0) < 1.5 and abs(l1 - l0) < 0.5 and v1 >= 0.0


def test_pjso_flag_wiring():
    base = StackConfig()
    assert base.pjso is False and with_extra_flags(base, parse_args([])) == base
    assert with_extra_flags(base, parse_args(["--pjso"])).pjso is True
