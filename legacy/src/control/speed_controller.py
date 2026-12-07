"""
SpeedController — situation-aware gas/brake controller.

Replaces the simplistic ``accel_to_carla()`` linear map with a closed-loop
speed controller that blends:

1. **PI feedback** on speed error  (v_ref - v_ego) -> throttle/brake
2. **Feedforward** from MPC acceleration command
3. **Deadband** — never apply throttle and brake simultaneously
4. **Rate limiting** — limit throttle/brake change per frame (anti-jerk)
5. **Situation-aware gains** — different behaviour for:
   - Straight cruise  (normal gains)
   - Curve approach   (proactive brake, reduced throttle)
   - Stop-and-go      (gentle throttle, progressive brake)
   - Emergency        (full brake, zero throttle)
   - Downhill         (extra brake feedforward)
   - Uphill           (extra throttle feedforward)

The controller is *pure* — it has no CARLA dependency and can be unit-tested
independently.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    from config import (
        MPC_MAX_ACCEL,
        MPC_MIN_ACCEL,
        TARGET_SPEED_KMH,
    )
    # Speed-controller tunables (all optional — fall back to defaults)
    from config import (
        SC_RATE_LIMIT_PER_FRAME,
        SC_INTEGRAL_CLIP,
        SC_CURVE_CURV_THRESHOLD,
        SC_DOWNHILL_PITCH_DEG,
        SC_UPHILL_PITCH_DEG,
        SC_STOP_GO_SPEED_MS,
        SC_CRUISE_KP, SC_CRUISE_KI, SC_CRUISE_FF_SCALE,
        SC_CRUISE_THROTTLE_MAX, SC_CRUISE_BRAKE_MAX,
        SC_CURVE_KP, SC_CURVE_KI, SC_CURVE_FF_SCALE,
        SC_CURVE_THROTTLE_MAX, SC_CURVE_BRAKE_MAX,
        SC_STOP_GO_KP, SC_STOP_GO_KI, SC_STOP_GO_FF_SCALE,
        SC_STOP_GO_THROTTLE_MAX, SC_STOP_GO_BRAKE_MAX,
        SC_DOWNHILL_KP, SC_DOWNHILL_KI, SC_DOWNHILL_FF_SCALE,
        SC_DOWNHILL_THROTTLE_MAX, SC_DOWNHILL_BRAKE_MAX,
        SC_UPHILL_KP, SC_UPHILL_KI, SC_UPHILL_FF_SCALE,
        SC_UPHILL_THROTTLE_MAX, SC_UPHILL_BRAKE_MAX,
    )
    _HAS_SC_CONFIG = True
except ImportError:  # pragma: no cover
    MPC_MAX_ACCEL = 3.0
    MPC_MIN_ACCEL = -5.0
    TARGET_SPEED_KMH = 25.0
    _HAS_SC_CONFIG = False


# -- Situation enum ----------------------------------------------------------
class DriveSituation(Enum):
    """Driving situation that selects controller gain set."""

    CRUISE = "cruise"          # normal straight-road driving
    CURVE_APPROACH = "curve"   # approaching / in a curve -> proactive brake
    STOP_GO = "stop_go"        # stop-and-go traffic -> gentle throttle/brake
    EMERGENCY = "emergency"    # AEB / collision -> full brake
    DOWNHILL = "downhill"      # downhill -> extra brake feedforward
    UPHILL = "uphill"          # uphill -> extra throttle feedforward


# -- Gain set per situation --------------------------------------------------
@dataclass(frozen=True)
class SituationGains:
    """PI gains + feedforward scale + deadband for one situation."""

    kp: float            # proportional gain on speed error
    ki: float            # integral gain (accumulated speed error)
    ff_scale: float      # feedforward scale on MPC accel
    deadband_ms: float   # speed-error deadband (m/s) — no throttle/brake inside
    throttle_max: float  # cap on throttle output [0, 1]
    brake_max: float     # cap on brake output [0, 1]


# Default gain sets — tuned for CARLA Lincoln MKZ at 20 Hz.
# Values come from config/default.yaml when available, else built-in defaults.
def _build_gains() -> dict[DriveSituation, SituationGains]:
    if _HAS_SC_CONFIG:
        return {
            DriveSituation.CRUISE: SituationGains(
                kp=SC_CRUISE_KP, ki=SC_CRUISE_KI, ff_scale=SC_CRUISE_FF_SCALE,
                deadband_ms=0.3, throttle_max=SC_CRUISE_THROTTLE_MAX,
                brake_max=SC_CRUISE_BRAKE_MAX,
            ),
            DriveSituation.CURVE_APPROACH: SituationGains(
                kp=SC_CURVE_KP, ki=SC_CURVE_KI, ff_scale=SC_CURVE_FF_SCALE,
                deadband_ms=0.2, throttle_max=SC_CURVE_THROTTLE_MAX,
                brake_max=SC_CURVE_BRAKE_MAX,
            ),
            DriveSituation.STOP_GO: SituationGains(
                kp=SC_STOP_GO_KP, ki=SC_STOP_GO_KI, ff_scale=SC_STOP_GO_FF_SCALE,
                deadband_ms=0.5, throttle_max=SC_STOP_GO_THROTTLE_MAX,
                brake_max=SC_STOP_GO_BRAKE_MAX,
            ),
            DriveSituation.EMERGENCY: SituationGains(
                kp=0.0, ki=0.0, ff_scale=0.0,
                deadband_ms=0.0, throttle_max=0.0, brake_max=1.0,
            ),
            DriveSituation.DOWNHILL: SituationGains(
                kp=SC_DOWNHILL_KP, ki=SC_DOWNHILL_KI,
                ff_scale=SC_DOWNHILL_FF_SCALE,
                deadband_ms=0.2, throttle_max=SC_DOWNHILL_THROTTLE_MAX,
                brake_max=SC_DOWNHILL_BRAKE_MAX,
            ),
            DriveSituation.UPHILL: SituationGains(
                kp=SC_UPHILL_KP, ki=SC_UPHILL_KI, ff_scale=SC_UPHILL_FF_SCALE,
                deadband_ms=0.3, throttle_max=SC_UPHILL_THROTTLE_MAX,
                brake_max=SC_UPHILL_BRAKE_MAX,
            ),
        }
    return {
        DriveSituation.CRUISE: SituationGains(
            kp=0.35, ki=0.05, ff_scale=1.0,
            deadband_ms=0.3, throttle_max=0.75, brake_max=0.6,
        ),
        DriveSituation.CURVE_APPROACH: SituationGains(
            kp=0.25, ki=0.02, ff_scale=0.8,
            deadband_ms=0.2, throttle_max=0.5, brake_max=0.7,
        ),
        DriveSituation.STOP_GO: SituationGains(
            kp=0.20, ki=0.03, ff_scale=0.6,
            deadband_ms=0.5, throttle_max=0.4, brake_max=0.5,
        ),
        DriveSituation.EMERGENCY: SituationGains(
            kp=0.0, ki=0.0, ff_scale=0.0,
            deadband_ms=0.0, throttle_max=0.0, brake_max=1.0,
        ),
        DriveSituation.DOWNHILL: SituationGains(
            kp=0.40, ki=0.05, ff_scale=1.2,
            deadband_ms=0.2, throttle_max=0.6, brake_max=0.8,
        ),
        DriveSituation.UPHILL: SituationGains(
            kp=0.30, ki=0.04, ff_scale=1.3,
            deadband_ms=0.3, throttle_max=0.85, brake_max=0.4,
        ),
    }


_GAINS: dict[DriveSituation, SituationGains] = _build_gains()


@dataclass
class SpeedControllerConfig:
    """Configuration for SpeedController."""

    max_accel: float = MPC_MAX_ACCEL          # m/s^2
    min_accel: float = MPC_MIN_ACCEL          # m/s^2 (negative)
    rate_limit_per_frame: float = (
        SC_RATE_LIMIT_PER_FRAME if _HAS_SC_CONFIG else 0.15
    )
    integral_clip: float = SC_INTEGRAL_CLIP if _HAS_SC_CONFIG else 2.0
    target_speed_ms: float = TARGET_SPEED_KMH / 3.6
    # Situation detection thresholds
    curve_curv_threshold: float = (
        SC_CURVE_CURV_THRESHOLD if _HAS_SC_CONFIG else 0.015
    )
    downhill_pitch_deg: float = (
        SC_DOWNHILL_PITCH_DEG if _HAS_SC_CONFIG else -3.0
    )
    uphill_pitch_deg: float = (
        SC_UPHILL_PITCH_DEG if _HAS_SC_CONFIG else 3.0
    )
    stop_go_speed_ms: float = (
        SC_STOP_GO_SPEED_MS if _HAS_SC_CONFIG else 2.0
    )


class SpeedController:
    """
    Situation-aware gas/brake controller.

    Usage::

        sc = SpeedController()
        throttle, brake = sc.compute(
            accel_mpc=accel,
            speed_ms=current_speed,
            v_ref=target_speed,
            curvature=curv_s,
            pitch_deg=pitch,
            dt=0.05,
        )
    """

    def __init__(self, cfg: Optional[SpeedControllerConfig] = None):
        self.cfg = cfg or SpeedControllerConfig()
        self._integral = 0.0
        self._prev_throttle = 0.0
        self._prev_brake = 0.0
        self._situation = DriveSituation.CRUISE
        logger.info(
            "SpeedController initialized (target=%.1f km/h, rate_limit=%.2f/frame)",
            self.cfg.target_speed_ms * 3.6,
            self.cfg.rate_limit_per_frame,
        )

    # -- Public API ----------------------------------------------------------
    def compute(
        self,
        accel_mpc: float,
        speed_ms: float,
        v_ref: float,
        curvature: float = 0.0,
        pitch_deg: float = 0.0,
        dt: float = 0.05,
        emergency: bool = False,
        stop_go: bool = False,
    ) -> tuple[float, float]:
        """
        Compute situation-aware (throttle, brake) in [0, 1].

        Args:
            accel_mpc:  MPC acceleration command (m/s^2).
            speed_ms:   Current ego speed (m/s).
            v_ref:      Reference / target speed (m/s).
            curvature:  Path curvature (1/m) for situation detection.
            pitch_deg:  Road pitch in degrees (+: uphill, -: downhill).
            dt:         Time step (s) for integral update.
            emergency:  Force emergency brake (AEB / collision).
            stop_go:    Force stop-and-go mode (traffic jam).

        Returns:
            (throttle, brake) each in [0, 1].
        """
        # -- 0. Emergency override ------------------------------------------
        if emergency:
            self._situation = DriveSituation.EMERGENCY
            throttle, brake = 0.0, 1.0
            return self._apply_rate_limit(throttle, brake)

        # -- 1. Detect situation --------------------------------------------
        self._situation = self._detect_situation(
            speed_ms, curvature, pitch_deg, stop_go
        )
        gains = _GAINS[self._situation]

        # -- 2. Speed error + deadband --------------------------------------
        speed_err = float(v_ref) - float(speed_ms)
        if abs(speed_err) < gains.deadband_ms:
            speed_err = 0.0  # inside deadband -> coast

        # -- 3. PI feedback -------------------------------------------------
        # Integral with anti-windup
        self._integral += speed_err * dt
        self._integral = float(
            np.clip(self._integral, -self.cfg.integral_clip, self.cfg.integral_clip)
        )

        pi_output = gains.kp * speed_err + gains.ki * self._integral

        # -- 4. Feedforward from MPC accel ----------------------------------
        ff_throttle = 0.0
        ff_brake = 0.0
        if accel_mpc >= 0:
            ff_throttle = gains.ff_scale * accel_mpc / max(self.cfg.max_accel, 0.1)
        else:
            min_dec = abs(self.cfg.min_accel)
            ff_brake = gains.ff_scale * (-accel_mpc) / max(min_dec, 0.1)

        # -- 5. Combine PI + feedforward ------------------------------------
        # Positive PI -> throttle, negative PI -> brake
        if pi_output >= 0:
            raw_throttle = ff_throttle + pi_output
            raw_brake = 0.0
        else:
            raw_throttle = 0.0
            raw_brake = ff_brake + (-pi_output)

        # -- 6. Clamp to situation limits -----------------------------------
        throttle = float(np.clip(raw_throttle, 0.0, gains.throttle_max))
        brake = float(np.clip(raw_brake, 0.0, gains.brake_max))

        # -- 7. Deadband enforcement (no simultaneous throttle + brake) -----
        throttle, brake = self._enforce_deadband(throttle, brake)

        # -- 8. Rate limiting (anti-jerk) -----------------------------------
        throttle, brake = self._apply_rate_limit(throttle, brake)

        return throttle, brake

    def reset(self) -> None:
        """Reset controller state (integral, prev values)."""
        self._integral = 0.0
        self._prev_throttle = 0.0
        self._prev_brake = 0.0
        self._situation = DriveSituation.CRUISE

    @property
    def situation(self) -> DriveSituation:
        """Current driving situation (for logging / dashboard)."""
        return self._situation

    # -- Internal helpers ----------------------------------------------------
    def _detect_situation(
        self,
        speed_ms: float,
        curvature: float,
        pitch_deg: float,
        stop_go: bool,
    ) -> DriveSituation:
        """Classify current driving situation from available signals."""
        if stop_go or speed_ms < self.cfg.stop_go_speed_ms:
            return DriveSituation.STOP_GO
        if pitch_deg <= self.cfg.downhill_pitch_deg:
            return DriveSituation.DOWNHILL
        if pitch_deg >= self.cfg.uphill_pitch_deg:
            return DriveSituation.UPHILL
        if abs(curvature) >= self.cfg.curve_curv_threshold:
            return DriveSituation.CURVE_APPROACH
        return DriveSituation.CRUISE

    @staticmethod
    def _enforce_deadband(throttle: float, brake: float) -> tuple[float, float]:
        """
        Ensure throttle and brake are not both active.
        If both > 0, keep the larger one and zero the other.
        """
        if throttle > 0.01 and brake > 0.01:
            if throttle >= brake:
                return throttle, 0.0
            return 0.0, brake
        return throttle, brake

    def _apply_rate_limit(self, throttle: float, brake: float) -> tuple[float, float]:
        """Limit throttle/brake change per frame to reduce jerk."""
        rl = self.cfg.rate_limit_per_frame
        throttle = self._clamp_rate(throttle, self._prev_throttle, rl)
        brake = self._clamp_rate(brake, self._prev_brake, rl)
        self._prev_throttle = throttle
        self._prev_brake = brake
        return throttle, brake

    @staticmethod
    def _clamp_rate(new: float, prev: float, rl: float) -> float:
        """Clamp ``new`` to within +/- rl of ``prev``."""
        delta = new - prev
        if abs(delta) > rl:
            new = prev + math.copysign(rl, delta)
        return max(0.0, min(1.0, new))
