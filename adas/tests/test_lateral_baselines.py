"""M3: LQR oracle, Pure Pursuit, Stanley: stability, signs, closed-loop convergence (CTL-04/09)."""
import math
from functools import partial

import numpy as np
import pytest

from adas.control.common import make_lateral_input
from adas.control.geometric import (PurePursuitConfig, StanleyConfig, pure_pursuit_step,
                                    stanley_step)
from adas.control.lqr import LqrConfig, lqr_gain, lqr_step
from adas.core.types import VehicleParams
from adas.road import tracks
from adas.sim.lateral_harness import initial_state_on_path, run_lateral
from adas.vehicle.kinematic import lateral_error_model

P = VehicleParams()
CTRL = {
    "lqr": partial(lqr_step, p=P, cfg=LqrConfig()),
    "pp": partial(pure_pursuit_step, p=P, cfg=PurePursuitConfig()),
    "stanley": partial(stanley_step, p=P, cfg=StanleyConfig()),
}


@pytest.mark.parametrize("v", [2.0, 5.0, 10.0, 16.7, 25.0, 30.0])
@pytest.mark.parametrize("kappa", [0.0, 0.02, -0.02])
def test_lqr_closed_loop_is_stable(v, kappa):
    m = lateral_error_model(v, kappa, P.wheelbase, P.tau_delta, 0.05)
    K, _ = lqr_gain(m, LqrConfig())
    eig = np.linalg.eigvals(m.A - m.B.reshape(3, 1) @ K)
    assert np.max(np.abs(eig)) < 1.0


@pytest.mark.parametrize("name", list(CTRL))
@pytest.mark.parametrize("e_y0", [1.0, -1.0])
def test_steer_sign_corrects_offset(name, e_y0):
    path = tracks.straight(100.0)
    s = initial_state_on_path(path, P, 10.0, e_y0, 10.0)
    cmd = CTRL[name](make_lateral_input(s, path, P))
    # right of path (e_y > 0) -> steer left (delta < 0)
    assert math.copysign(1.0, cmd.delta) == -math.copysign(1.0, e_y0)


@pytest.mark.parametrize("name", list(CTRL))
@pytest.mark.parametrize("v", [10.0, 20.0])
def test_converges_from_1m_offset_on_straight(name, v):
    path = tracks.straight(400.0)
    s0 = initial_state_on_path(path, P, 5.0, 1.0, v)
    tr = run_lateral(CTRL[name], path, P, s0, v_ref=v, t_end=12.0)
    assert abs(tr.e_y[-1]) < 0.05
    assert np.max(np.abs(tr.e_y)) < 1.2          # no large overshoot beyond the initial offset
    assert np.min(tr.e_y) > -0.5                  # bounded overshoot to the other side


V_DEG = 40.0 / 3.6  # DEGRADED speed cap (STATE_CONTROL_DESIGN §3.3); PP only drives below it


@pytest.mark.parametrize("name,v", [("lqr", 15.0), ("stanley", 15.0), ("pp", V_DEG)])
def test_tracks_r100_arc(name, v):
    """Measured [SIM-SURROGATE]: PP at 15 m/s settles ~0.58 m outside (understeer, no integral
    action), so PP is only asserted inside its DEGRADED operating envelope v <= v_deg."""
    path = tracks.arc(radius=100.0, angle=math.pi / 2, lead_in=30.0, lead_out=30.0)
    s0 = initial_state_on_path(path, P, 1.0, 0.0, v)
    tr = run_lateral(CTRL[name], path, P, s0, v_ref=v, t_end=20.0)
    on_arc = (tr.s > 50.0) & (tr.s < 30.0 + 100.0 * math.pi / 2)
    assert np.max(np.abs(tr.e_y[on_arc])) < 0.3
