"""Unit tests for SpeedController — no torch/casadi required."""

import importlib.util
import sys
from pathlib import Path

import pytest

# Load speed_controller.py directly to avoid control/__init__.py importing casadi.
_SC_PATH = Path(__file__).resolve().parents[2] / "src" / "control" / "speed_controller.py"
_spec = importlib.util.spec_from_file_location("speed_controller_mod", _SC_PATH)
sc_mod = importlib.util.module_from_spec(_spec)
sys.modules["speed_controller_mod"] = sc_mod
_spec.loader.exec_module(sc_mod)

SpeedController = sc_mod.SpeedController
DriveSituation = sc_mod.DriveSituation


class TestSpeedControllerBasic:
    def test_cruise_acceleration(self):
        sc = SpeedController()
        # speed_err = 7 - 5 = 2 m/s -> throttle expected
        t, b = sc.compute(accel_mpc=1.0, speed_ms=5.0, v_ref=7.0)
        assert t > 0.0
        assert b == 0.0
        assert sc.situation == DriveSituation.CRUISE

    def test_cruise_deceleration(self):
        sc = SpeedController()
        # speed_err = 5 - 7 = -2 m/s -> brake expected
        t, b = sc.compute(accel_mpc=-1.0, speed_ms=7.0, v_ref=5.0)
        assert b > 0.0
        assert t == 0.0

    def test_deadband_coast(self):
        sc = SpeedController()
        # speed_err = 0.1 < deadband 0.3 -> coast
        t, b = sc.compute(accel_mpc=0.0, speed_ms=7.0, v_ref=7.1)
        assert t == 0.0
        assert b == 0.0

    def test_no_simultaneous_throttle_brake(self):
        sc = SpeedController()
        for _ in range(20):
            t, b = sc.compute(accel_mpc=2.0, speed_ms=3.0, v_ref=10.0)
            assert not (t > 0.01 and b > 0.01), f"throttle={t}, brake={b} both active"

    def test_output_in_range(self):
        sc = SpeedController()
        for v in [0, 2, 5, 10, 20]:
            for a in [-5, -1, 0, 1, 3]:
                t, b = sc.compute(accel_mpc=a, speed_ms=float(v), v_ref=10.0)
                assert 0.0 <= t <= 1.0
                assert 0.0 <= b <= 1.0


class TestSpeedControllerSituations:
    def test_emergency_override(self):
        sc = SpeedController()
        t, b = sc.compute(accel_mpc=1.0, speed_ms=5.0, v_ref=7.0, emergency=True)
        assert t == 0.0
        assert b > 0.0
        assert sc.situation == DriveSituation.EMERGENCY

    def test_curve_detection(self):
        sc = SpeedController()
        sc.compute(accel_mpc=0.0, speed_ms=8.0, v_ref=8.0, curvature=0.05)
        assert sc.situation == DriveSituation.CURVE_APPROACH

    def test_stop_go_detection(self):
        sc = SpeedController()
        sc.compute(accel_mpc=0.0, speed_ms=1.0, v_ref=0.0)
        assert sc.situation == DriveSituation.STOP_GO

    def test_stop_go_forced(self):
        sc = SpeedController()
        sc.compute(accel_mpc=0.0, speed_ms=10.0, v_ref=10.0, stop_go=True)
        assert sc.situation == DriveSituation.STOP_GO

    def test_downhill_detection(self):
        sc = SpeedController()
        sc.compute(accel_mpc=0.0, speed_ms=10.0, v_ref=10.0, pitch_deg=-5.0)
        assert sc.situation == DriveSituation.DOWNHILL

    def test_uphill_detection(self):
        sc = SpeedController()
        sc.compute(accel_mpc=0.0, speed_ms=10.0, v_ref=10.0, pitch_deg=5.0)
        assert sc.situation == DriveSituation.UPHILL

    def test_cruise_default(self):
        sc = SpeedController()
        sc.compute(accel_mpc=0.0, speed_ms=10.0, v_ref=10.0, curvature=0.001)
        assert sc.situation == DriveSituation.CRUISE


class TestSpeedControllerRateLimit:
    def test_rate_limit_throttle(self):
        sc = SpeedController()
        # First frame: throttle ramps from 0
        t1, _ = sc.compute(accel_mpc=3.0, speed_ms=0.0, v_ref=20.0)
        assert t1 <= 0.15 + 1e-9  # rate_limit_per_frame default
        # Second frame: throttle can increase by at most 0.15
        t2, _ = sc.compute(accel_mpc=3.0, speed_ms=0.0, v_ref=20.0)
        assert t2 - t1 <= 0.15 + 1e-9

    def test_rate_limit_brake(self):
        sc = SpeedController()
        # brake ramps from 0
        _, b1 = sc.compute(accel_mpc=-5.0, speed_ms=20.0, v_ref=0.0)
        assert b1 <= 0.15 + 1e-9


class TestSpeedControllerReset:
    def test_reset_clears_state(self):
        sc = SpeedController()
        sc.compute(accel_mpc=3.0, speed_ms=0.0, v_ref=20.0)
        sc.reset()
        assert sc.situation == DriveSituation.CRUISE
        t, b = sc.compute(accel_mpc=0.0, speed_ms=10.0, v_ref=10.0)
        # After reset, rate limit starts from 0 again
        assert t <= 0.15 + 1e-9
        assert b == 0.0


class TestSpeedControllerIntegral:
    def test_integral_accumulates(self):
        sc = SpeedController()
        # Persistent speed error should accumulate integral -> more throttle over time
        t1, _ = sc.compute(accel_mpc=0.0, speed_ms=5.0, v_ref=10.0, dt=0.1)
        t2, _ = sc.compute(accel_mpc=0.0, speed_ms=5.0, v_ref=10.0, dt=0.1)
        t3, _ = sc.compute(accel_mpc=0.0, speed_ms=5.0, v_ref=10.0, dt=0.1)
        # Throttle should generally increase (subject to rate limit)
        assert t3 >= t1

    def test_integral_anti_windup(self):
        sc = SpeedController()
        # Long persistent error should not blow up integral
        for _ in range(1000):
            sc.compute(accel_mpc=0.0, speed_ms=0.0, v_ref=20.0, dt=0.1)
        # Should still produce valid output
        t, b = sc.compute(accel_mpc=0.0, speed_ms=0.0, v_ref=20.0, dt=0.1)
        assert 0.0 <= t <= 1.0
        assert 0.0 <= b <= 1.0
