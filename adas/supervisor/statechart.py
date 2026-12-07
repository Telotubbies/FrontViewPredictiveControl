"""Supervisor statechart, table v2 (STATE_CONTROL_DESIGN.md §3.2) - the table is DATA.

Guards are written in disjunctive normal form over named boolean literals of `Guards`
("name" or "!name"), not as lambdas, so the table can be validated (unique priority per source
state, every literal resolves, every guard used), tested exhaustively, and exported to a model
checker. Semantics (§2): at most one transition per tick; outgoing transitions of the active
state are tried in ascending priority; the first enabled one fires.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum


class SupState(str, Enum):
    INIT = "INIT"            # S0
    STANDBY = "STANDBY"      # S1
    ENGAGED = "ENGAGED"      # S2
    DEGRADED = "DEGRADED"    # S3
    MRM = "MRM"              # S4
    SAFE_STOP = "SAFE_STOP"  # S5
    FAULT = "FAULT"          # S6
    SHUTDOWN = "SHUTDOWN"    # S7


@dataclass(frozen=True, slots=True)
class Guards:
    """Boolean abstraction of one tick's inputs (computed by supervisor.guards)."""
    end_or_quit: bool = False
    f_fatal: bool = False              # latched
    reset_and_restart: bool = False
    init_failed: bool = False          # an INIT step failed or t_in_state > T_init
    init_ready: bool = False
    engage_request: bool = False
    h_ok: bool = False                 # all monitors OK for >= T_hyst
    c_ge_engage: bool = False
    v_le_engage: bool = False
    aeb_asserting: bool = False        # AEB in {PARTIAL, FULL, HOLD}
    collision: bool = False
    lane_age_gt_max: bool = False      # age_lane > T_lane_max
    recovery_failed: bool = False
    frame_stall: bool = False
    f_rec: bool = False
    c_lt_lo: bool = False
    n_fail_ge1: bool = False
    lane_age_gt: bool = False          # age_lane > T_lane
    driver_disengage: bool = False
    t_deg_exceeded: bool = False
    n_fail_ge_max: bool = False
    recovered_held: bool = False       # H_ok & c >= c_hi & n_fail = 0 held for T_hyst
    driver_takeover: bool = False
    stopped_held: bool = False         # v < v_stop for >= T_stop
    reset_to_standby: bool = False
    loc_lost: bool = False             # M9 localization lost (only in loc_mode="est")
    hmi_rmf: bool = False              # DMS escalation requested a risk-mitigation manoeuvre


GUARD_NAMES = tuple(f.name for f in fields(Guards))
Clause = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Transition:
    tid: str
    sources: frozenset[SupState]
    target: SupState
    priority: int
    guard: tuple[Clause, ...]          # DNF: any clause true; clause = all literals true

    def enabled(self, g: Guards) -> bool:
        return any(all(_lit(g, x) for x in clause) for clause in self.guard)


def _lit(g: Guards, lit: str) -> bool:
    return not getattr(g, lit[1:]) if lit.startswith("!") else getattr(g, lit)


S = SupState
_ALL_BUT_SHUTDOWN = frozenset(s for s in S if s is not S.SHUTDOWN)
_NOT_FAULT_SHUTDOWN = frozenset(s for s in S if s not in (S.FAULT, S.SHUTDOWN))


def _t(tid, src, dst, pri, *clauses) -> Transition:
    src = frozenset(src) if isinstance(src, (set, frozenset, tuple)) else frozenset({src})
    return Transition(tid, src, dst, pri, tuple(tuple(c) for c in clauses))


TABLE: tuple[Transition, ...] = (
    _t("T13", _ALL_BUT_SHUTDOWN, S.SHUTDOWN, 0, ["end_or_quit"]),
    _t("T1", _NOT_FAULT_SHUTDOWN, S.FAULT, 1, ["f_fatal"]),
    _t("T12", S.FAULT, S.SHUTDOWN, 1, ["reset_and_restart"]),
    _t("T3", S.INIT, S.FAULT, 2, ["init_failed"]),
    _t("T2", S.INIT, S.STANDBY, 3, ["init_ready"]),
    _t("T4", S.STANDBY, S.ENGAGED, 2,
       ["engage_request", "h_ok", "c_ge_engage", "v_le_engage", "!aeb_asserting"]),
    _t("T6b", (S.ENGAGED, S.DEGRADED), S.MRM, 2, ["collision"]),
    _t("T6", S.ENGAGED, S.MRM, 3, ["lane_age_gt_max"], ["recovery_failed"], ["frame_stall"],
       ["loc_lost"], ["hmi_rmf"]),
    _t("T5", S.ENGAGED, S.DEGRADED, 4, ["f_rec"], ["c_lt_lo"], ["n_fail_ge1"], ["lane_age_gt"]),
    _t("T7", S.ENGAGED, S.STANDBY, 5, ["driver_disengage"]),
    _t("T9", S.DEGRADED, S.MRM, 3, ["t_deg_exceeded"], ["lane_age_gt_max"], ["n_fail_ge_max"],
       ["frame_stall"], ["loc_lost"], ["hmi_rmf"]),
    _t("T14", S.DEGRADED, S.STANDBY, 4, ["driver_disengage"]),
    _t("T8", S.DEGRADED, S.ENGAGED, 5, ["recovered_held"]),
    _t("T15", S.MRM, S.STANDBY, 2, ["driver_takeover"]),
    _t("T10", S.MRM, S.SAFE_STOP, 3, ["stopped_held"]),
    _t("T11", S.SAFE_STOP, S.STANDBY, 2, ["reset_to_standby", "h_ok"]),
)


def outgoing(state: SupState, table: tuple[Transition, ...] = TABLE) -> list[Transition]:
    return sorted((t for t in table if state in t.sources), key=lambda t: t.priority)


def step(state: SupState, g: Guards,
         table: tuple[Transition, ...] = TABLE) -> tuple[SupState, Transition | None]:
    for t in outgoing(state, table):
        if t.enabled(g):
            return t.target, t
    return state, None


def validate_table(table: tuple[Transition, ...] = TABLE) -> list[str]:
    """Return a list of problems (empty = valid): unique priority per source state, all
    literals resolve to Guards fields, every Guards field used, no self-loops, SHUTDOWN terminal."""
    problems = []
    for s in SupState:
        pris = [t.priority for t in outgoing(s, table)]
        if len(pris) != len(set(pris)):
            problems.append(f"priority tie in {s.value}: {pris}")
    used = set()
    for t in table:
        if t.target in t.sources:
            problems.append(f"{t.tid}: self-loop")
        if SupState.SHUTDOWN in t.sources:
            problems.append(f"{t.tid}: leaves SHUTDOWN")
        for clause in t.guard:
            if not clause:
                problems.append(f"{t.tid}: empty clause (always true)")
            for lit in clause:
                name = lit.lstrip("!")
                if name not in GUARD_NAMES:
                    problems.append(f"{t.tid}: unknown guard literal {lit!r}")
                used.add(name)
    problems += [f"unused guard {n!r}" for n in GUARD_NAMES if n not in used]
    return problems


def successors(state: SupState, table: tuple[Transition, ...] = TABLE) -> set[SupState]:
    """States reachable in one tick when guards are unconstrained (environment chooses freely);
    includes staying (no transition enabled)."""
    return {state} | {t.target for t in outgoing(state, table)}
