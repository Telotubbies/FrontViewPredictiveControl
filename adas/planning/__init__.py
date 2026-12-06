"""Tactical behaviour planning (lane change, overtaking, evade) [SIM-SURROGATE].

Every threshold in this package is a PROPOSED surrogate value. The lane change reference is a
quintic minimum-jerk profile; the behaviour layer is a pure statechart. Neither is a validated
calibration and nothing here claims parity with a commercial system.
"""
from adas.planning.behavior import (BehaviorConfig, BehaviorInputs, BehaviorMemory,
                                    BehaviorOutput, BehaviorState, GapAssessment, LaneObject,
                                    behavior_step, lane_gap, lane_of, rss_safe_distance)
from adas.planning.lane_change import (PEAK_QUINTIC_ACCEL, LaneChangeConfig, LaneChangePlan,
                                       accel_at, manoeuvre_duration, offset_at,
                                       plan_lane_change, rate_at)

__all__ = [
    "PEAK_QUINTIC_ACCEL", "BehaviorConfig", "BehaviorInputs", "BehaviorMemory",
    "BehaviorOutput", "BehaviorState", "GapAssessment", "LaneChangeConfig", "LaneChangePlan",
    "LaneObject", "accel_at", "behavior_step", "lane_gap", "lane_of", "manoeuvre_duration",
    "offset_at", "plan_lane_change", "rate_at", "rss_safe_distance",
]
