"""Regulatory-style post-run checks over a simulation log (see checks.py) [SIM-SURROGATE].

Not a compliance module: each check encodes a design target read from regulation text (UN R79,
UN R152, UN R171) and evaluates it on one surrogate run. Passing is not type-approval evidence,
and a check whose needed log column is absent reports NOT_APPLICABLE instead of guessing.
"""
from adas.compliance.checks import (CheckResult, CheckStatus, check_aeb_decel,
                                    check_aeb_fcw_lead, check_indicator_off, check_lat_accel,
                                    check_lat_jerk, check_lc_ay_curvature, check_lc_duration,
                                    check_speed_cap, evaluate_all, log_columns)

__all__ = [
    "CheckResult", "CheckStatus", "check_aeb_decel", "check_aeb_fcw_lead",
    "check_indicator_off", "check_lat_accel", "check_lat_jerk", "check_lc_ay_curvature",
    "check_lc_duration", "check_speed_cap", "evaluate_all", "log_columns",
]
