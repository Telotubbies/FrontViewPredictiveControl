"""Regulatory-style post-run checks over a simulation log [SIM-SURROGATE].

A log is a mapping {column: np.ndarray}; log_columns(run_log) turns a runner `RunLog` into one.
Every check reads only the columns it needs and returns NOT_APPLICABLE when one is missing - it
never substitutes a default for absent evidence. `a_y` is the plant truth v*r and `kappa` the
true road curvature, both logged per tick.

Lane-change window (the definition every lane-change check uses): a maximal run of consecutive
ticks with `beh == "LANE_CHANGE"` (the behaviour planner's committed manoeuvre). The direction is
`beh_dir` when that column exists, else the sign of the net `e_y_ref` change across the window.
The lateral motion starts at the window's first tick. The indicator lead is the logged time from
the first same-side `indicator_cmd` sample to that tick; the FCW lead is the logged time from the
first `fcw == True` sample to the first PARTIAL/FULL sample. Leads have one-sample resolution.

Statuses: PASS / FAIL / NOT_APPLICABLE. PASS means the logged surrogate run stayed inside the
stated design target. It is NOT type-approval evidence for UN R79, UN R152, UN R171, ISO 15622
or any other regulation; see README.md.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from adas.sim.runner import RunLog

TOL = 1e-9
A_Y_LIMIT = 3.0                 # [m/s^2] design target
A_Y_TOL = 0.3                   # [m/s^2] measurement/tracking tolerance on top of it
J_LAT_LIMIT = 5.0               # [m/s^3] |mean d a_y/dt| over a 0.5 s window
JERK_WINDOW = 0.5               # [s]
LC_AY_ALLOWANCE = 1.0           # [m/s^2] lateral accel above the curvature demand in a lane change
T_IND_R171 = 3.0                # [s] indicator on before the lateral motion
T_IND_R79 = 1.0                 # [s] lateral movement starts after the indicator
T_LC_MAX = 5.0                  # [s] lane-change duration
T_IND_OFF = 0.5                 # [s] indicator off after the manoeuvre
T_FCW_LEAD = 0.8                # [s] FCW before PARTIAL/FULL
A_FULL_MIN = 5.0                # [m/s^2] deceleration achieved while FULL is commanded
UNAVOIDABLE_COL = "fcw_lead_unavoidable"   # optional bool column: onset excused when True
AEB_BRAKING = ("PARTIAL", "FULL")
AEB_ANY_BRAKING = ("PARTIAL", "FULL", "HOLD")

SRC_R79_AY = "UN R79 rev4, lateral-acceleration target 3.0 m/s^2 (as read, not certified)"
SRC_R79_JERK = ("UN R79 rev4 / UN R171, lateral jerk 5 m/s^3 over 0.5 s "
                "(as read, not certified)")
SRC_R79_LC = ("UN R79 Category C, lane change adds <= 1.0 m/s^2 over v^2|kappa| "
              "(as read, not certified)")
SRC_R171_IND = "UN R171 00 series, indicator >= 3 s before the manoeuvre (as read, not certified)"
SRC_R79_IND = "UN R79 Category C, movement >= 1 s after the indicator (as read, not certified)"
SRC_R79_DUR = "UN R79 Category C, manoeuvre completes in < 5 s (as read, not certified)"
SRC_R171_OFF = "UN R171, indicator off <= 0.5 s after the manoeuvre (as read, not certified)"
SRC_R152_FCW = "UN R152 5.2.1.1, FCW lead >= 0.8 s (as read, not certified)"
SRC_R152_DEC = "UN R152, >= 5 m/s^2 achieved while FULL (design target, not certified)"
SRC_CAP = "caller-supplied v_legal_max (design cap, not certified)"


class CheckStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    status: CheckStatus
    value: float | None = None
    limit: float | None = None
    source: str = ""
    detail: str = ""


def log_columns(run_log: RunLog) -> dict[str, np.ndarray]:
    """Every column the runner wrote, as {name: ndarray}; nothing is invented for absent ones."""
    return {name: np.asarray(values) for name, values in run_log.rows.items()}


def _col(cols: Mapping[str, np.ndarray], name: str) -> np.ndarray | None:
    return np.asarray(cols[name]) if name in cols else None


def _lat_accel(cols: Mapping[str, np.ndarray]) -> np.ndarray | None:
    """Body lateral acceleration a_y = v r + d v_y/dt when v, r, v_y and t are logged.

    The runner's a_y column is v r (steady-state form); it omits the side-slip rate, which in a
    lane change made v r read 0.1-0.3 m/s^2 HIGH and in an evade 0.3 m/s^2 LOW [SIM-SURROGATE
    measured]. Falls back to the logged a_y column (e.g. synthetic logs) when they are absent."""
    v, r, v_y, t = (_col(cols, k) for k in ("v", "r", "v_y", "t"))
    if v is None or r is None or v_y is None or t is None or t.size < 2:
        return _col(cols, "a_y")
    return v.astype(float) * r.astype(float) + np.gradient(v_y.astype(float), t.astype(float))


def _strings(cols: Mapping[str, np.ndarray], name: str) -> np.ndarray | None:
    c = _col(cols, name)
    return None if c is None else c.astype(str)


def _times(cols: Mapping[str, np.ndarray]) -> np.ndarray | None:
    t = _col(cols, "t")
    return None if t is None else t.astype(float)


def _dt(cols: Mapping[str, np.ndarray]) -> float | None:
    t = _times(cols)
    if t is None or t.size < 2:
        return None
    step = float(np.median(np.diff(t)))
    return step if step > 0.0 and np.isfinite(step) else None


def _peak(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    return float(np.max(x)) if x.size else None


def _status(ok: bool) -> CheckStatus:
    return CheckStatus.PASS if ok else CheckStatus.FAIL


def _na(name: str, source: str, reason: str, limit: float | None = None) -> CheckResult:
    return CheckResult(name, CheckStatus.NOT_APPLICABLE, None, limit, source, reason)


def _runs(values: np.ndarray, target: str) -> list[tuple[int, int]]:
    """[(start, end_exclusive)] of consecutive ticks whose string value equals target."""
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, value in enumerate(values):
        if value == target and start is None:
            start = i
        elif value != target and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(values)))
    return out


def _lc_windows(cols: Mapping[str, np.ndarray]) -> list[tuple[int, int]] | None:
    """Maximal LANE_CHANGE runs; None when the log has no behaviour state column."""
    beh = _strings(cols, "beh")
    return None if beh is None else _runs(beh, "LANE_CHANGE")


def _lc_side(cols: Mapping[str, np.ndarray], a: int, b: int) -> str | None:
    """Manoeuvre side: beh_dir when logged, else the sign of the net e_y_ref change."""
    direc = _col(cols, "beh_dir")
    if direc is not None and int(direc[a]) != 0:
        return "RIGHT" if int(direc[a]) > 0 else "LEFT"
    ref = _col(cols, "e_y_ref")
    if ref is None:
        return None
    shift = float(ref[b - 1]) - float(ref[a])
    if abs(shift) < TOL:
        return None
    return "RIGHT" if shift > 0.0 else "LEFT"


def check_lat_accel(cols: Mapping[str, np.ndarray]) -> CheckResult:
    """Peak |a_y| over the whole run <= 3.0 + 0.3 m/s^2."""
    name, src = "lat_accel", SRC_R79_AY
    ay = _lat_accel(cols)
    if ay is None:
        return _na(name, src, "no a_y column")
    peak = _peak(np.abs(ay.astype(float)))
    if peak is None:
        return _na(name, src, "no finite a_y sample")
    limit = A_Y_LIMIT + A_Y_TOL
    return CheckResult(name, _status(peak <= limit + TOL), peak, limit, src,
                       f"peak |a_y| {peak:.3f} vs {A_Y_LIMIT} + {A_Y_TOL} m/s^2")


def check_lat_jerk(cols: Mapping[str, np.ndarray]) -> CheckResult:
    """Every 0.5 s window: |mean d a_y/dt| <= 5 m/s^3 (window mean = endpoint difference)."""
    name, src = "lat_jerk_0p5s_avg", SRC_R79_JERK
    ay, dt = _lat_accel(cols), _dt(cols)
    if ay is None or dt is None:
        return _na(name, src, "needs a_y and t columns", J_LAT_LIMIT)
    n = max(1, int(round(JERK_WINDOW / dt)))
    y = ay.astype(float)
    if y.size <= n:
        return _na(name, src, f"log shorter than one {JERK_WINDOW} s window", J_LAT_LIMIT)
    peak = _peak(np.abs(y[n:] - y[:-n]) / (n * dt))
    if peak is None:
        return _na(name, src, "no finite window", J_LAT_LIMIT)
    return CheckResult(name, _status(peak <= J_LAT_LIMIT + TOL), peak, J_LAT_LIMIT, src,
                       f"worst {JERK_WINDOW} s window mean |d a_y/dt| {peak:.3f} m/s^3")


def check_lc_ay_curvature(cols: Mapping[str, np.ndarray]) -> CheckResult:
    """Inside LANE_CHANGE windows: |a_y| - v^2 |kappa| <= 1.0 m/s^2."""
    name, src = "lc_a_y_above_curvature", SRC_R79_LC
    windows = _lc_windows(cols)
    ay, kap, v = _lat_accel(cols), _col(cols, "kappa"), _col(cols, "v")
    if windows is None:
        return _na(name, src, "no beh column", LC_AY_ALLOWANCE)
    if not windows:
        return _na(name, src, "no LANE_CHANGE window", LC_AY_ALLOWANCE)
    if ay is None or kap is None or v is None:
        return _na(name, src, "needs a_y, kappa and v columns", LC_AY_ALLOWANCE)
    resid = np.abs(ay.astype(float)) - v.astype(float) ** 2 * np.abs(kap.astype(float))
    idx = np.concatenate([np.arange(a, b) for a, b in windows])
    peak = _peak(resid[idx])
    if peak is None:
        return _na(name, src, "no finite sample inside a lane change", LC_AY_ALLOWANCE)
    return CheckResult(name, _status(peak <= LC_AY_ALLOWANCE + TOL), peak, LC_AY_ALLOWANCE,
                       src, f"peak manoeuvre a_y {peak:.3f} m/s^2 above v^2|kappa|")


def _indicator_lead(cols: Mapping[str, np.ndarray], window: tuple[int, int],
                    side: str) -> float | None:
    """Logged time from the first same-side lamp sample to the window's first tick."""
    lamp, t = _strings(cols, "indicator_cmd"), _times(cols)
    if lamp is None or t is None:
        return None
    i = window[0] - 1
    while i >= 0 and lamp[i] == side:
        i -= 1
    return float(t[window[0]] - t[i + 1])


def _indicator_check(cols: Mapping[str, np.ndarray], name: str, limit: float,
                     src: str) -> CheckResult:
    windows = _lc_windows(cols)
    if windows is None:
        return _na(name, src, "no beh column", limit)
    if not windows:
        return _na(name, src, "no LANE_CHANGE window", limit)
    leads: list[float] = []
    for a, b in windows:
        side = _lc_side(cols, a, b)
        lead = _indicator_lead(cols, (a, b), side) if side is not None else None
        if lead is None:
            return _na(name, src, "needs direction, indicator_cmd and t columns", limit)
        leads.append(lead)
    lead = min(leads)
    return CheckResult(name, _status(lead >= limit - TOL), lead, limit, src,
                       f"shortest indicator lead {lead:.2f} s over {len(leads)} lane change(s)")


def check_lc_duration(cols: Mapping[str, np.ndarray]) -> CheckResult:
    """Longest LANE_CHANGE window <= 5 s (a window still open at the log end is measured)."""
    name, src = "lc_duration", SRC_R79_DUR
    windows = _lc_windows(cols)
    if windows is None:
        return _na(name, src, "no beh column", T_LC_MAX)
    if not windows:
        return _na(name, src, "no LANE_CHANGE window", T_LC_MAX)
    dt = _dt(cols)
    if dt is None:
        return _na(name, src, "no t column", T_LC_MAX)
    worst = max((b - a) * dt for a, b in windows)
    return CheckResult(name, _status(worst <= T_LC_MAX + TOL), worst, T_LC_MAX, src,
                       f"longest of {len(windows)} lane change(s) {worst:.2f} s")


def check_indicator_off(cols: Mapping[str, np.ndarray]) -> CheckResult:
    """After each LANE_CHANGE window the same-side lamp is off within 0.5 s."""
    name, src = "indicator_off_after_lc", SRC_R171_OFF
    windows = _lc_windows(cols)
    if windows is None:
        return _na(name, src, "no beh column", T_IND_OFF)
    if not windows:
        return _na(name, src, "no LANE_CHANGE window", T_IND_OFF)
    lamp, t = _strings(cols, "indicator_cmd"), _times(cols)
    if lamp is None or t is None:
        return _na(name, src, "needs indicator_cmd and t columns", T_IND_OFF)
    delays: list[float] = []
    for a, b in windows:
        side = _lc_side(cols, a, b)
        if side is None:
            return _na(name, src, "needs a manoeuvre direction", T_IND_OFF)
        i = b
        while i < lamp.size and lamp[i] == side:
            i += 1
        delays.append(float(t[i] - t[b]) if i < lamp.size else np.inf)
    worst = max(delays)
    return CheckResult(name, _status(worst <= T_IND_OFF + TOL), worst, T_IND_OFF, src,
                       f"longest lamp tail {worst:.2f} s after {len(delays)} lane change(s)")


def check_aeb_fcw_lead(cols: Mapping[str, np.ndarray]) -> CheckResult:
    """Every PARTIAL/FULL onset >= 0.8 s of FCW, unless the tick is flagged unavoidable.

    The lead is the logged time from the first FCW-on sample to the braking-onset sample.
    `fcw_lead_unavoidable` is the optional flag column (not logged by the runner today); without
    it an unavoidable onset is scored like any other.
    """
    name, src = "aeb_fcw_lead", SRC_R152_FCW
    aeb, fcw, t = _strings(cols, "aeb"), _col(cols, "fcw"), _times(cols)
    if aeb is None or fcw is None or t is None:
        return _na(name, src, "needs aeb, fcw and t columns", T_FCW_LEAD)
    braking = np.isin(aeb, AEB_BRAKING)
    before = np.concatenate(([False], np.isin(aeb[:-1], AEB_ANY_BRAKING)))
    onsets = np.flatnonzero(braking & ~before)
    if onsets.size == 0:
        return _na(name, src, "no PARTIAL/FULL onset", T_FCW_LEAD)
    flag = _col(cols, UNAVOIDABLE_COL)
    leads, excused = [], 0
    for i in onsets:
        if flag is not None and bool(flag[i]):
            excused += 1
            continue
        j = int(i)
        while j > 0 and bool(fcw[j - 1]):
            j -= 1
        leads.append(float(t[i] - t[j]))
    if not leads:
        return CheckResult(name, CheckStatus.PASS, None, T_FCW_LEAD, src,
                           f"{excused} onset(s), all flagged unavoidable")
    lead = min(leads)
    return CheckResult(name, _status(lead >= T_FCW_LEAD - TOL), lead, T_FCW_LEAD, src,
                       f"shortest FCW lead {lead:.2f} s over {len(leads)} onset(s)"
                       + (f", {excused} unavoidable excused" if excused else ""))


def check_aeb_decel(cols: Mapping[str, np.ndarray]) -> CheckResult:
    """Peak achieved deceleration while the AEB level is FULL is at least 5 m/s^2."""
    name, src = "aeb_decel", SRC_R152_DEC
    aeb, a = _strings(cols, "aeb"), _col(cols, "a")
    if aeb is None or a is None:
        return _na(name, src, "needs aeb and a columns", A_FULL_MIN)
    full = aeb == "FULL"
    if not full.any():
        return _na(name, src, "no FULL tick", A_FULL_MIN)
    peak = _peak(-a.astype(float)[full])
    if peak is None:
        return _na(name, src, "no finite a while FULL", A_FULL_MIN)
    return CheckResult(name, _status(peak >= A_FULL_MIN - TOL), peak, A_FULL_MIN, src,
                       f"peak deceleration while FULL {peak:.2f} m/s^2")


def check_speed_cap(cols: Mapping[str, np.ndarray],
                    v_legal_max: float | None = None) -> CheckResult:
    """Peak speed <= v_legal_max when the caller supplies one; otherwise NOT_APPLICABLE."""
    name, src = "speed_cap", SRC_CAP
    v = _col(cols, "v")
    if v is None:
        return _na(name, src, "no v column", v_legal_max)
    if v_legal_max is None:
        return _na(name, src, "no v_legal_max supplied", None)
    if v_legal_max < 0.0:
        raise ValueError("check_speed_cap: v_legal_max must be >= 0")
    peak = _peak(v.astype(float))
    if peak is None:
        return _na(name, src, "no finite v sample", v_legal_max)
    return CheckResult(name, _status(peak <= v_legal_max + TOL), peak, v_legal_max, src,
                       f"peak speed {peak:.3f} m/s")


def evaluate_all(cols: Mapping[str, np.ndarray],
                 v_legal_max: float | None = None) -> tuple[CheckResult, ...]:
    """Run every check once on one log (see log_columns); order is stable for reporting."""
    return (check_lat_accel(cols),
            check_lat_jerk(cols),
            check_lc_ay_curvature(cols),
            _indicator_check(cols, "indicator_before_lateral_r171", T_IND_R171, SRC_R171_IND),
            _indicator_check(cols, "indicator_before_lateral_r79", T_IND_R79, SRC_R79_IND),
            check_lc_duration(cols),
            check_indicator_off(cols),
            check_aeb_fcw_lead(cols),
            check_aeb_decel(cols),
            check_speed_cap(cols, v_legal_max))
