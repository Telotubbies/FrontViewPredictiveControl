"""M2: controller model, exact discretisation, surrogate plant (CTL-01/03 prerequisites)."""
import dataclasses
import math

import numpy as np
import pytest

from adas.core.types import ActuatorCmd, VehicleParams
from adas.vehicle.kinematic import kinematic_yaw_rate, lateral_error_model
from adas.vehicle.plant import PlantState, plant_step, rear_axle_pose, understeer_gradient

P = VehicleParams()
DT = 0.05


def _run(state, cmd, t, params=P, dt=DT):
    for _ in range(int(round(t / dt))):
        state = plant_step(state, cmd, params, dt)
    return state


def test_kinematic_yaw_rate():
    assert kinematic_yaw_rate(v=10.0, delta=0.1, wheelbase=2.8) == pytest.approx(10 * math.tan(0.1) / 2.8)


def _rk4_linear(Ac, Bc, wc, x0, u, dt, n=2000):
    h = dt / n
    x = x0.copy()
    f = lambda z: Ac @ z + Bc * u + wc
    for _ in range(n):
        k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


@pytest.mark.parametrize("v,kappa", [(5.0, 0.0), (15.0, 0.02), (25.0, -0.01)])
def test_exact_zoh_matches_rk4(v, kappa):
    m = lateral_error_model(v=v, kappa=kappa, wheelbase=P.wheelbase, tau_delta=P.tau_delta, dt=DT)
    x0 = np.array([0.3, -0.05, 0.01])
    u = 0.04
    x_rk = _rk4_linear(m.Ac, m.Bc, m.wc, x0, u, DT)
    x_d = m.A @ x0 + m.B * u + m.w
    np.testing.assert_allclose(x_d, x_rk, atol=1e-9)


def test_error_model_feedforward_cancels_curvature():
    """At delta = delta_ff = atan(L kappa) and zero errors, the error state is an equilibrium."""
    kappa = 0.02
    m = lateral_error_model(v=15.0, kappa=kappa, wheelbase=P.wheelbase, tau_delta=P.tau_delta, dt=DT)
    d_ff = math.atan(P.wheelbase * kappa)
    x = np.array([0.0, 0.0, d_ff])
    np.testing.assert_allclose(m.A @ x + m.B * d_ff + m.w, x, atol=1e-12)


def test_positive_steer_turns_right_plus_y():
    s = _run(PlantState(v=10.0), ActuatorCmd(delta=0.1, accel=0.0), 2.0)
    assert s.y > 0.5 and s.psi > 0.0 and s.r > 0.0


def test_steady_state_matches_understeer_gradient():
    params = dataclasses.replace(P, drag_coeff=0.0, rolling_accel=0.0)
    delta = 0.02
    s = _run(PlantState(v=15.0), ActuatorCmd(delta=delta, accel=0.0), 10.0, params)
    K = understeer_gradient(params)
    assert K > 0.0  # midsize sedan understeers
    r_ss = s.v * delta / (params.wheelbase + K * s.v ** 2)
    assert s.r == pytest.approx(r_ss, rel=0.01)


def test_plant_tends_to_kinematic_with_stiff_tyres():
    params = dataclasses.replace(P, c_front=P.c_front * 1e3, c_rear=P.c_rear * 1e3,
                                 drag_coeff=0.0, rolling_accel=0.0)
    s = _run(PlantState(v=10.0), ActuatorCmd(delta=0.1, accel=0.0), 5.0, params, dt=0.01)
    assert s.r == pytest.approx(kinematic_yaw_rate(s.v, s.delta, params.wheelbase), rel=0.005)


def test_steering_lag_rate_limit_and_saturation():
    s = _run(PlantState(v=10.0), ActuatorCmd(delta=2.0, accel=0.0), 0.1)
    assert s.delta <= P.delta_rate_max * 0.1 + 1e-9
    s = _run(s, ActuatorCmd(delta=2.0, accel=0.0), 5.0)
    assert s.delta == pytest.approx(P.delta_max, abs=1e-3)


def test_braking_capped_by_friction_and_no_reverse():
    s0 = PlantState(v=20.0)
    s1 = _run(s0, ActuatorCmd(delta=0.0, accel=-50.0), 1.0)
    decel = (s0.v - s1.v) / 1.0
    assert decel <= P.mu * 9.81 + 0.5  # + drag/rolling margin
    s2 = _run(s1, ActuatorCmd(delta=0.0, accel=-50.0), 10.0)
    assert s2.v == 0.0


def test_rear_axle_pose():
    s = PlantState(x=10.0, y=0.0, psi=0.0)
    x, y, psi = rear_axle_pose(s, P)
    assert x == pytest.approx(10.0 - P.l_r) and y == 0.0 and psi == 0.0


def test_plant_rejects_non_finite_command():
    with pytest.raises(ValueError):
        plant_step(PlantState(v=5.0), ActuatorCmd(delta=float("nan"), accel=0.0), P, DT)
