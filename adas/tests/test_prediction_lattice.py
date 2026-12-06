"""--prediction: the lattice collision check consumes multi-modal predicted obstacles."""
from dataclasses import replace

import numpy as np

from adas.carla_bridge.run_carla import parse_args, with_extra_flags
from adas.core.types import ObjectKind
from adas.sim.pipeline import StackConfig, lattice_obstacles
from adas.sim.sensors import ActorTruth

CAR = ActorTruth(1, 40.0, 0.0, 6.0, 0.0, 4.5, 1.9, ObjectKind.VEHICLE)
PED = ActorTruth(2, 30.0, 3.0, 0.0, 0.0, 0.5, 0.5, ObjectKind.PEDESTRIAN, v_l=-1.4)


def test_default_is_constant_velocity_two_point_mode():
    (ob,) = lattice_obstacles([CAR], StackConfig())
    assert len(ob.modes) == 1 and len(ob.modes[0].t) == 2
    assert ob.modes[0].s[1] == 40.0 + 2.25 + 6.0 * 5.0


def test_prediction_gives_multiple_modes_and_pedestrian_cv():
    cfg = replace(StackConfig(), prediction=True)
    car, ped = lattice_obstacles([CAR, PED], cfg)
    assert len(car.modes) >= 2 and len(ped.modes) == 1
    assert all(m.t[0] == 0.0 and len(m.t) > 10 for m in car.modes)
    assert np.isclose(ped.modes[0].l[-1], 3.0 - 1.4 * 5.0, atol=0.2)       # CV across the lane
    assert car.modes[0].s[-1] > car.modes[0].s[0]


def test_prediction_flag_wiring():
    base = StackConfig()
    assert with_extra_flags(base, parse_args([])) == base
    assert with_extra_flags(base, parse_args(["--prediction"])).prediction is True
