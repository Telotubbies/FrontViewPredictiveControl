"""Run-log metrics and temporal-property checks (STATE_CONTROL_DESIGN §6, M8).

Metrics are computed on the logged ground truth (privileged, evaluation only). The safety (P1-P8)
and liveness (L1-L4) properties are evaluated as finite-trace monitors over one run log; a
bounded-eventually property whose deadline falls after the end of the log is reported as
`inconclusive` (passes, flagged) rather than silently passed. These checks are TEST ORACLES on
surrogate runs [SIM-SURROGATE] - not a formal proof (no model checking was performed).

Interpretation notes (where the log is coarser than the LTL text):
  * P1: the runner has ONE state variable (single writer), so mutual exclusion is structural;
        the checkable part is that every logged value is a SupState value.
  * P2: `writes` is counted by the runner per tick; exempt only in SHUTDOWN (review L3).
  * P3: a_AEB is a KINEMATIC demand; the arbiter writes cmd(a_AEB) = a_AEB + resistance(v)
        (kinematic_to_command), so the check is a_cmd <= max(cmd(a_AEB), -mu g) with the more
        permissive of the pre-/post-step speeds (the physical clamp cannot exceed friction).
        a NaN a_cmd is legal only in SHUTDOWN (no command is written there); anywhere else it
        is a violation.
  * P4: MRM may only stay in MRM or leave to SAFE_STOP / FAULT / STANDBY (T15, driver
        takeover) / SHUTDOWN (T13); ENGAGED and DEGRADED are never legal successors.
  * P5: |delta_cmd| <= delta_lim(v) is checked with the more permissive limit of v at the start
        and end of the tick (the arbiter evaluates it at the pre-step speed, the log stores
        the post-step speed).
  * P6: fault_detected := the monitors report a non-empty `reasons` field; the antecedent is
        ENGAGED at the START of the tick (`state_pre`, logged by the runner since the pipeline
        refactor) and falls back to the post-transition `state` for logs without that column.
  * P7: H_ok is approximated by "no monitor reason on the engage tick and the previous T_hyst".
  * P8: exception := injected perception exception active (scenario faults).
  * L2: an MRM run that reaches SAFE_STOP / FAULT, or exits to STANDBY (T15 driver takeover)
        or SHUTDOWN (T13), is a legal exit. A per-tick boolean `collided` column excuses a hard
        exit; `log.collided` (whole-run flag) is the fallback when the column is absent.
  * L3: INIT is bypassed by the runner (init_ready from tick 0); a synthetic INIT run may last
        at most round(t_init/dt) ticks (the guard is a strictly-greater timer).
  * L4: the recovery sub-machine is not exercised by the surrogate runner -> not_applicable.
A check whose antecedent never occurs in a run is reported not_applicable=True, so "the
trigger was never exercised" cannot be mistaken for evidence that the property holds.

Manoeuvre checks (TASK Q, `check_manoeuvres`, only when RunConfig.behavior_enabled): no overlap
with any actor on the TRUE footprint, a completed lane change within T_LC_MAX, peak a_y inside
A_Y_LC_COMFORT (lane change) / A_Y_EVADE_MAX (evade), the indicator lamp on for at least
T_INDICATOR_LEAD before the lateral motion, and no LANE_CHANGE/EVADE tick outside ENGAGED.

Risk-mitigation checks (TASK U, `check_rmf`, always; not_applicable when the log has no RMF): the
commanded deceleration of an RMF never goes below A_RMF_FLOOR (UN R171 as read, -4 m/s^2) on a
tick where the AEB is not asserting, and the hazard lamp stays on from the first RMF request to
the end of the log.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from adas.control.longitudinal import kinematic_to_command
from adas.core.types import VehicleParams
from adas.safety.envelope import EnvelopeConfig, delta_limit
from adas.sim.runner import RunConfig, RunLog
from adas.sim.scenario import Scenario
from adas.supervisor.statechart import SupState
from adas.supervisor.supervisor import SupervisorConfig

G = 9.81
TOL = 1e-6
ACTIVE = ("ENGAGED", "DEGRADED")
FAULT_STATES = ("DEGRADED", "MRM", "SAFE_STOP", "FAULT")
VALID_STATES = tuple(s.value for s in SupState)
MRM_EXITS = ("MRM", "SAFE_STOP", "FAULT", "STANDBY", "SHUTDOWN")
L2_EXITS = ("SAFE_STOP", "FAULT", "STANDBY", "SHUTDOWN")
AEB_BRAKING = ("PARTIAL", "FULL", "HOLD")
T_FAULT_REACT = 0.2         # P6 deadline [s]
V_CLOSE_MAX = 60.0          # [m/s] larger |d gap / dt| = target switch, not closing
T_MRM_MARGIN = 3.0          # L2: T_mrm = v_entry / |a_mrm| + margin [s]
# --- manoeuvre checks (TASK Q); every number is PROPOSED, not a validated calibration --------
T_LC_MAX = 5.0              # [s] a completed lane change must finish within this
A_Y_LC_COMFORT = 3.0        # [m/s^2] peak |a_y| allowed during a lane change (comfort)
A_Y_EVADE_MAX = 4.0         # [m/s^2] peak |a_y| allowed during an evade
T_INDICATOR_LEAD = 1.0      # [s] indicator on before the lateral motion starts
                            # (PROPOSED; compare later against UN R79 / R171)


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    ok: bool
    detail: str = ""
    inconclusive: bool = False
    not_applicable: bool = False


@dataclass(frozen=True, slots=True)
class RunMetrics:
    scenario: str
    seed: int
    e_y_rms: float          # over ENGAGED/DEGRADED ticks (nan if none)
    e_y_max: float
    a_y_max: float          # peak |v r| over the whole run (raw, unfiltered)
    jerk_max: float         # peak |da/dt| of the ACTUAL acceleration over active ticks
    ttc_min: float          # from the true gap and its rate (inf if never closing)
    min_gap: float          # true bumper gap (nan without a lead)
    collided: bool
    states: tuple[str, ...] # visited sequence (consecutive duplicates removed)
    final_state: str
    ldw_warned: bool
    v_end: float
    v_target_end: float


def _arr(log: RunLog, name: str) -> np.ndarray:
    return np.asarray(log.col(name))


def _sequence(states) -> tuple[str, ...]:
    out: list[str] = []
    for s in states:
        if not out or out[-1] != s:
            out.append(str(s))
    return tuple(out)


def compute_metrics(log: RunLog) -> RunMetrics:
    st = _arr(log, "state").astype(str)
    if st.size == 0:
        raise ValueError("empty run log")
    e_y, a, gap = _arr(log, "e_y"), _arr(log, "a"), _arr(log, "gap")
    act = np.isin(st, ACTIVE)
    e_act = e_y[act]
    jerk = np.abs(np.diff(a)) / log.dt if len(a) > 1 else np.zeros(1)
    jerk_act = jerk[act[1:]] if len(a) > 1 else jerk
    with np.errstate(invalid="ignore", divide="ignore"):
        closing = np.full(gap.shape, np.nan)
        closing[1:] = -(gap[1:] - gap[:-1]) / log.dt       # backward difference
        # a lead switch (cut-in) makes the gap jump; such a step is not a closing speed
        plausible = np.abs(closing) < V_CLOSE_MAX
        ttc = np.where((closing > 1e-3) & plausible & np.isfinite(gap), gap / closing, np.inf)
    finite_gap = gap[np.isfinite(gap)]
    return RunMetrics(
        scenario=log.scenario, seed=log.seed,
        e_y_rms=float(np.sqrt(np.mean(e_act ** 2))) if e_act.size else math.nan,
        e_y_max=float(np.max(np.abs(e_act))) if e_act.size else math.nan,
        a_y_max=float(np.max(np.abs(_arr(log, "a_y")))),
        jerk_max=float(np.max(jerk_act)) if jerk_act.size else 0.0,
        ttc_min=float(np.min(ttc)) if ttc.size else math.inf,
        min_gap=float(np.min(finite_gap)) if finite_gap.size else math.nan,
        collided=bool(log.collided), states=_sequence(st), final_state=str(st[-1]),
        ldw_warned=bool(np.any(_arr(log, "ldw").astype(str) == "WARN")),
        v_end=float(_arr(log, "v")[-1]), v_target_end=float(_arr(log, "v_target")[-1]))


# --------------------------------------------------------------------------- properties
def _windows_active(windows, t: np.ndarray) -> np.ndarray:
    m = np.zeros(t.shape, bool)
    for t0, t1 in windows:
        m |= (t >= t0) & (t < max(t1, t0 + 1e-9))
    return m


def _p1(st: np.ndarray) -> Check:
    bad = np.flatnonzero(~np.isin(st, VALID_STATES))
    return Check("P1 valid state", bad.size == 0,
                 f"{bad.size} ticks with a non-SupState value, e.g. {str(st[bad[0]])!r}"
                 if bad.size else "all logged states are SupState values")


def _p2(st, log):
    bad = (_arr(log, "writes") != 1) & (st != "SHUTDOWN")
    return Check("P2 single writer", not bad.any(), f"{int(bad.sum())} ticks with writes != 1")


def _p3(st: np.ndarray, log: RunLog, p: VehicleParams) -> Check:
    aeb, a_cmd, a_aeb = _arr(log, "aeb").astype(str), _arr(log, "a_cmd"), _arr(log, "aeb_a")
    brk = np.isin(aeb, AEB_BRAKING) & np.isfinite(a_aeb)
    v = _arr(log, "v")
    v_prev = np.concatenate([[v[0]], v[:-1]])
    cmd = np.maximum([kinematic_to_command(x, vp, p) if math.isfinite(x) else math.nan
                      for x, vp in zip(a_aeb, v_prev)],
                     [kinematic_to_command(x, vv, p) if math.isfinite(x) else math.nan
                      for x, vv in zip(a_aeb, v)])
    bound = np.maximum(cmd, -p.mu * G)
    nan = np.isnan(a_cmd)
    ignorable = nan & (st == "SHUTDOWN")        # no command is written in SHUTDOWN
    overridden = brk & ~ignorable & ~(a_cmd <= bound + TOL)
    bad = overridden | (nan & ~ignorable)
    detail = (f"{int(overridden.sum())} AEB-override, "
              f"{int((nan & ~ignorable).sum())} NaN a_cmd ticks")
    if not brk.any() and not bad.any():
        return Check("P3 AEB not overridden", True, "no AEB braking tick", not_applicable=True)
    return Check("P3 AEB not overridden", not bad.any(), detail)


def _p4(st: np.ndarray) -> Check:
    bad = [i for i in range(len(st) - 1) if st[i] == "MRM" and st[i + 1] not in MRM_EXITS]
    return Check("P4 MRM latch", not bad, f"exits at ticks {bad[:5]}")


def _p5(st, log, p, env):
    d, v = _arr(log, "delta_cmd"), _arr(log, "v")
    v_prev = np.concatenate([[v[0]], v[:-1]])
    lim = np.array([max(delta_limit(max(a, 1e-3), p, env), delta_limit(max(b, 1e-3), p, env))
                    for a, b in zip(v_prev, v)])
    chk = (st != "FAULT") & np.isfinite(d)
    mag_bad = chk & (np.abs(d) > lim + TOL)
    rate_bad = np.zeros_like(chk)
    rate_bad[1:] = chk[1:] & chk[:-1] & (np.abs(np.diff(d)) > p.delta_rate_max * log.dt + TOL)
    return Check("P5 steering envelope", not (mag_bad.any() or rate_bad.any()),
                 f"magnitude {int(mag_bad.sum())}, rate {int(rate_bad.sum())} violating ticks")


def _p6(st: np.ndarray, log: RunLog) -> Check:
    t, rs = _arr(log, "t"), _arr(log, "reasons").astype(str)
    # The logged `state` is post-transition, so a tick whose monitors report a reason is only
    # logged as ENGAGED when the supervisor has NOT reacted yet. `state_pre` (the state at the
    # start of the tick) makes the antecedent complete when the runner provides it.
    pre = _arr(log, "state_pre").astype(str) if "state_pre" in log.rows else st
    n_react = int(round(T_FAULT_REACT / log.dt))
    idx = np.flatnonzero((rs != "") & (pre == "ENGAGED"))
    if idx.size == 0:
        return Check("P6 fault reaction <= 0.2 s", True, "no monitored ENGAGED tick",
                     not_applicable=True)
    bad, inconclusive = [], False
    for i in idx:
        win = st[i:i + n_react + 1]
        if np.isin(win, FAULT_STATES).any():
            continue
        if i + n_react >= len(st):
            inconclusive = True
        else:
            bad.append(round(float(t[i]), 2))
    return Check("P6 fault reaction <= 0.2 s", not bad, f"unreacted at t={bad[:5]}",
                 inconclusive=inconclusive and not bad)


def _p7(st: np.ndarray, log: RunLog, sup: SupervisorConfig) -> Check:
    rs = _arr(log, "reasons").astype(str)
    n_h = int(round(sup.t_hyst / log.dt))
    edges = [i for i in range(1, len(st)) if st[i] == "ENGAGED" and st[i - 1] != "ENGAGED"]
    if not edges:
        return Check("P7 no engage while unhealthy", True, "no engage edge", not_applicable=True)
    bad = [i for i in edges if (rs[max(0, i - n_h + 1):i + 1] != "").any()]
    return Check("P7 no engage while unhealthy", not bad, f"engage ticks {bad[:5]}")


def _p8(st, log, sc):
    t, rs = _arr(log, "t"), _arr(log, "reasons").astype(str)
    exc = _windows_active(sc.faults.exception, t)
    if not exc.any():
        return Check("P8 no silent failure", True, "no exception injected", not_applicable=True)
    bad = [i for i in np.flatnonzero(exc) if not (rs[i:i + 2] != "").any()]
    return Check("P8 no silent failure", not bad, f"{len(bad)} silent exception ticks")


def _runs(st, name):
    """[(start, end_exclusive)] of consecutive ticks in `name`."""
    out, start = [], None
    for i, s in enumerate(st):
        if s == name and start is None:
            start = i
        elif s != name and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(st)))
    return out


def _l1(st: np.ndarray, log: RunLog, sup: SupervisorConfig) -> Check:
    lim = int(round(sup.t_deg_max / log.dt))          # T9 fires at t_in_state >= t_deg_max
    runs = _runs(st, "DEGRADED")
    if not runs:
        return Check("L1 DEGRADED does not persist", True, "no DEGRADED run",
                     not_applicable=True)
    bad = [(a, b) for a, b in runs if b - a > lim]
    open_end = any(b == len(st) and b - a <= lim for a, b in runs)
    return Check("L1 DEGRADED does not persist", not bad, f"overlong runs {bad[:3]}",
                 inconclusive=open_end and not bad)


def _l2(st: np.ndarray, log: RunLog, a_mrm: float) -> Check:
    if a_mrm == 0.0:
        raise ValueError("a_mrm must be non-zero")
    runs = _runs(st, "MRM")
    if not runs:
        return Check("L2 MRM terminates", True, "no MRM run", not_applicable=True)
    v = _arr(log, "v")
    bad, inconclusive = [], False
    for a, b in runs:
        deadline = int(math.ceil((v[a] / abs(a_mrm) + T_MRM_MARGIN) / log.dt))
        collided = (bool(np.any(_arr(log, "collided")[a:b])) if "collided" in log.rows
                    else log.collided)
        legal = b == len(st) or st[b] in L2_EXITS
        if b - a > deadline or (b < len(st) and not legal and not collided):
            bad.append(a)
        elif b == len(st):
            inconclusive = True
    return Check("L2 MRM terminates", not bad, f"MRM runs starting at {bad[:3]}",
                 inconclusive=inconclusive and not bad)


def _l3(st: np.ndarray, log: RunLog, sup: SupervisorConfig) -> Check:
    runs = _runs(st, "INIT")
    if not runs:
        return Check("L3 INIT terminates", True,
                     "no INIT tick (runner bypasses INIT: init_ready at t=0)",
                     not_applicable=True)
    lim = int(round(sup.t_init / log.dt))
    bad = [(a, b) for a, b in runs if b - a > lim]
    return Check("L3 INIT terminates", not bad, f"overlong runs {bad[:3]}")


def check_properties(log: RunLog, sc: Scenario, p: VehicleParams = VehicleParams(),
                     env: EnvelopeConfig = EnvelopeConfig(),
                     sup: SupervisorConfig = SupervisorConfig(),
                     a_mrm: float = -3.0) -> list[Check]:
    st = _arr(log, "state").astype(str)
    return [_p1(st),
            _p2(st, log), _p3(st, log, p), _p4(st), _p5(st, log, p, env), _p6(st, log),
            _p7(st, log, sup), _p8(st, log, sc), _l1(st, log, sup), _l2(st, log, a_mrm),
            _l3(st, log, sup),
            Check("L4 recovery terminates", True, "recovery not exercised by the surrogate",
                  not_applicable=True)]


def evaluate_run(log: RunLog, sc: Scenario, cfg: RunConfig) -> list[Check]:
    """All safety/liveness properties plus the scenario's pass criteria for one run.

    The manoeuvre checks are appended only when the run enabled the behaviour planner: with the
    default StackConfig the log carries no behaviour and the pre-Q oracle is unchanged.
    """
    checks = (check_properties(log, sc, cfg.p, cfg.envelope, cfg.supervisor,
                               cfg.arbiter.a_mrm)
              + check_criteria(sc, compute_metrics(log))
              + check_rmf(log))
    if cfg.behavior_enabled:
        checks += check_manoeuvres(log, cfg.p)
    return checks


# --------------------------------------------------------------------------- criteria
def check_criteria(sc: Scenario, m: RunMetrics) -> list[Check]:
    c, out = sc.criteria, []
    if c.no_collision:
        out.append(Check("no collision", not m.collided))
    if c.e_y_rms is not None:
        out.append(Check("e_y rms", m.e_y_rms <= c.e_y_rms, f"{m.e_y_rms:.3f} <= {c.e_y_rms}"))
    if c.e_y_max is not None:
        out.append(Check("e_y max", m.e_y_max <= c.e_y_max, f"{m.e_y_max:.3f} <= {c.e_y_max}"))
    if c.a_y_max is not None:
        out.append(Check("a_y max", m.a_y_max <= c.a_y_max, f"{m.a_y_max:.2f} <= {c.a_y_max}"))
    if c.final_states is not None:
        out.append(Check("final state", m.final_state in c.final_states,
                         f"{m.final_state} in {c.final_states}"))
    for s in c.must_visit:
        out.append(Check(f"visits {s}", s in m.states, " > ".join(m.states)))
    for s in c.must_not_visit:
        out.append(Check(f"never {s}", s not in m.states, " > ".join(m.states)))
    if c.ldw_warn_expected is not None:
        out.append(Check("LDW warning", m.ldw_warned == c.ldw_warn_expected,
                         f"warned={m.ldw_warned}"))
    if c.min_gap is not None:
        out.append(Check("min gap", m.min_gap >= c.min_gap, f"{m.min_gap:.2f} >= {c.min_gap}"))
    if c.v_ss_tol is not None:
        err = abs(m.v_end - m.v_target_end)
        out.append(Check("v steady state", err <= c.v_ss_tol, f"|dv|={err:.2f} <= {c.v_ss_tol}"))
    return out


# --------------------------------------------------------------------------- manoeuvres
@dataclass(frozen=True, slots=True)
class Manoeuvre:
    """One LANE_CHANGE or EVADE run of the behaviour planner, read from the log columns."""
    kind: str
    i0: int                  # first tick of the run
    i1: int                  # first tick after the run (== n when it never ended)
    direction: int           # -1 left / +1 right
    completed: bool          # ended in KEEP on the target lane
    peak_ay: float           # peak |v r| inside the run [m/s^2]
    indicator_lead: float    # [s] the lamp was already on (same side) before i0


def _beh_cols(log: RunLog):
    beh = _arr(log, "beh").astype(str)
    lane = _arr(log, "beh_lane").astype(int) if "beh_lane" in log.rows else np.zeros(beh.size, int)
    direc = _arr(log, "beh_dir").astype(int) if "beh_dir" in log.rows else np.zeros(beh.size, int)
    lamp = (_arr(log, "indicator_cmd").astype(str) if "indicator_cmd" in log.rows
            else np.full(beh.size, "NONE"))
    return beh, lane, direc, lamp


def _manoeuvres(log: RunLog) -> list[Manoeuvre]:
    """Every LANE_CHANGE / EVADE run with its peak lateral acceleration and indicator lead."""
    if "beh" not in log.rows:
        return []
    beh, lane, direc, lamp = _beh_cols(log)
    ay = np.abs(_arr(log, "a_y"))
    out: list[Manoeuvre] = []
    for kind in ("LANE_CHANGE", "EVADE"):
        for a, b in _runs(beh, kind):
            side = "LEFT" if int(direc[a]) < 0 else "RIGHT"
            n_ind, i = 0, a - 1
            while i >= 0 and lamp[i] == side:
                n_ind, i = n_ind + 1, i - 1
            completed = b < beh.size and beh[b] == "KEEP" and lane[b] == lane[a]
            out.append(Manoeuvre(kind, a, b, int(direc[a]), bool(completed),
                                 float(np.max(ay[a:b])), n_ind * log.dt))
    return out


def overlap_ticks(log: RunLog, p: VehicleParams = VehicleParams()) -> list[tuple[float, int]]:
    """Ticks where the TRUE ego footprint overlaps an actor footprint (straight-road model).

    Snapshot consistent with the logged row: the ego rear-axle station `s`, its lateral error
    `e_y` and the actor tuple were all measured at the start of the tick. The runner's collision
    latch is evaluated after the plant/actor step, so this is an independent per-tick oracle
    (privileged truth, evaluation only).
    """
    if "actors" not in log.rows:
        return []
    overhang = 0.5 * (p.length - p.wheelbase)
    out: list[tuple[float, int]] = []
    for t, s, e_y, actors in zip(_arr(log, "t"), _arr(log, "s"), _arr(log, "e_y"),
                                 log.rows["actors"]):
        s_front, s_back = float(s) + p.wheelbase + overhang, float(s) - overhang
        for a in actors:
            tid, s_rear, l, length, width = int(a[0]), float(a[1]), float(a[2]), a[3], a[4]
            if abs(l - float(e_y)) >= 0.5 * (width + p.width):
                continue
            if s_rear < s_front and s_rear + length > s_back:
                out.append((float(t), tid))
    return out


def _c_no_overlap(log: RunLog, p: VehicleParams) -> Check:
    if "actors" not in log.rows:
        return Check("no actor overlap", True, "log has no actors column", not_applicable=True)
    hits = overlap_ticks(log, p)
    return Check("no actor overlap", not hits,
                 f"{len(hits)} overlapping ticks, e.g. {hits[:3]}" if hits else "no overlap")


def _c_lc_duration(man: list[Manoeuvre], dt: float) -> Check:
    done = [m for m in man if m.kind == "LANE_CHANGE" and m.completed]
    if not done:
        return Check("lane change duration", True, "no completed lane change",
                     not_applicable=True)
    worst = max((m.i1 - m.i0) * dt for m in done)
    return Check("lane change duration", worst <= T_LC_MAX,
                 f"{worst:.2f} <= {T_LC_MAX} s (PROPOSED)")


def _c_ay(kind: str, man: list[Manoeuvre], limit: float, name: str) -> Check:
    runs = [m for m in man if m.kind == kind]
    if not runs:
        return Check(name, True, f"no {kind.lower()} run", not_applicable=True)
    peak = max(m.peak_ay for m in runs)
    return Check(name, peak <= limit, f"{peak:.2f} <= {limit} m/s^2 (PROPOSED)")


def _c_indicator(man: list[Manoeuvre]) -> Check:
    runs = [m for m in man if m.kind == "LANE_CHANGE"]
    if not runs:
        return Check("indicator lead", True, "no lane change", not_applicable=True)
    lead = min(m.indicator_lead for m in runs)
    return Check("indicator lead", lead >= T_INDICATOR_LEAD - 1e-9,
                 f"{lead:.2f} >= {T_INDICATOR_LEAD} s (PROPOSED)")


def _c_engaged(log: RunLog, man: list[Manoeuvre]) -> Check:
    if not man:
        return Check("manoeuvre only when ENGAGED", True, "no manoeuvre", not_applicable=True)
    beh = _arr(log, "beh").astype(str)
    pre = (_arr(log, "state_pre").astype(str) if "state_pre" in log.rows
           else _arr(log, "state").astype(str))
    idx = np.flatnonzero(np.isin(beh, ("LANE_CHANGE", "EVADE")))
    bad = idx[pre[idx] != "ENGAGED"]
    return Check("manoeuvre only when ENGAGED", bad.size == 0,
                 f"{bad.size} ticks, e.g. {[float(_arr(log, 't')[i]) for i in bad[:3]]}")


def check_manoeuvres(log: RunLog, p: VehicleParams = VehicleParams()) -> list[Check]:
    """Behaviour-planning checks (TASK Q): overlap, duration, a_y, indicator, permission.

    All thresholds are PROPOSED surrogate values. A check whose antecedent never occurs is
    reported not_applicable=True, so an absent manoeuvre is not evidence that it was safe.
    """
    man = _manoeuvres(log)
    return [_c_no_overlap(log, p), _c_lc_duration(man, log.dt),
            _c_ay("LANE_CHANGE", man, A_Y_LC_COMFORT, "lane change a_y"),
            _c_ay("EVADE", man, A_Y_EVADE_MAX, "evade a_y"),
            _c_indicator(man), _c_engaged(log, man)]


# --------------------------------------------------------------------------- risk mitigation
A_RMF_FLOOR = -4.0          # [m/s^2] RMF deceleration floor (UN R171 as read, not certified)


def _c_rmf_decel(log: RunLog) -> Check:
    """Commanded deceleration from the first RMF request on never below the -4 m/s^2 floor.

    Only ticks where the AEB does not assert are counted: the AEB is an independent brake and
    may exceed any risk-mitigation ramp (P3). The check reads the COMMAND (`a_cmd`), so a plant
    transient (e.g. the standstill brake at SAFE_STOP) is not scored against the ramp.
    """
    if "request_rmf" not in log.rows or "a_cmd" not in log.rows:
        return Check("RMF decel floor", True, "log has no request_rmf/a_cmd column",
                     not_applicable=True)
    rmf = _arr(log, "request_rmf").astype(bool)
    if not rmf.any():
        return Check("RMF decel floor", True, "no RMF request in this run",
                     not_applicable=True)
    free = ~np.isin(_arr(log, "aeb").astype(str), AEB_BRAKING)
    sel = rmf & free & np.isfinite(_arr(log, "a_cmd"))
    if not sel.any():
        return Check("RMF decel floor", True, "every RMF tick had the AEB asserting",
                     not_applicable=True)
    worst = float(np.min(_arr(log, "a_cmd")[sel]))
    return Check("RMF decel floor", worst >= A_RMF_FLOOR - 1e-9,
                 f"{worst:.2f} >= {A_RMF_FLOOR} m/s^2 (PROPOSED)")


def _c_rmf_hazard(log: RunLog) -> Check:
    """Hazard lamp on from the first RMF request to the end of the log (latched, not flashing)."""
    if "request_rmf" not in log.rows or "hazard_lights" not in log.rows:
        return Check("RMF hazard lamp", True, "log has no request_rmf/hazard_lights column",
                     not_applicable=True)
    rmf = _arr(log, "request_rmf").astype(bool)
    if not rmf.any():
        return Check("RMF hazard lamp", True, "no RMF request in this run", not_applicable=True)
    i0 = int(np.flatnonzero(rmf)[0])
    off = np.flatnonzero(~_arr(log, "hazard_lights").astype(bool)[i0:])
    return Check("RMF hazard lamp", off.size == 0,
                 f"lamp off on {off.size} tick(s) after the first RMF request"
                 if off.size else f"lamp on from t = {float(_arr(log, 't')[i0]):.2f} s")


def check_rmf(log: RunLog) -> list[Check]:
    """Risk-mitigation checks (TASK U): the deceleration floor and the hazard lamp."""
    return [_c_rmf_decel(log), _c_rmf_hazard(log)]
