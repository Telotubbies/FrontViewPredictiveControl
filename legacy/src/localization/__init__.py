"""Localization module — EKF-based visual-inertial localization.

Modules:
- ekf: Extended Kalman Filter (bicycle model + lane/GPS updates)
- map_matcher: Lane-level map matching on CARLA HD map
- visual_localizer: Fuses DSUNet + odometry + map for pose estimation
"""
from localization.ekf import EKF, EKFState
from localization.map_matcher import MapMatcher, LaneMatch
from localization.visual_localizer import VisualLocalizer, LocalizedPose

__all__ = [
    "EKF", "EKFState",
    "MapMatcher", "LaneMatch",
    "VisualLocalizer", "LocalizedPose",
]
