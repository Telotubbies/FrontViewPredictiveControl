"""Supervisor: Health + driver + vehicle -> Guards (with timers) -> statechart step.

Timers are evaluated with the inputs of the CURRENT tick, then the table fires at most one
transition (STATE_CONTROL_DESIGN §2). Timers that belong to a state (t_in_state, t_deg) reset on
every state change. F_fatal is latched until the FAULT -> SHUTDOWN reset.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from adas.core.types import DriverInput, Health
from adas.supervisor.statechart import Guards, SupState, Transition, step


@dataclass(frozen=True, slots=True)
class SupervisorConfig:
    t_lane: float = 0.15
    t_lane_max: float = 1.0
    t_deg_max: float = 10.0
    c_engage: float = 0.7
    c_hi: float = 0.6
    c_lo: float = 0.4
    n_fail_max: int = 3
    v_stop: float = 0.1
    t_stop: float = 0.5
    t_init: float = 5.0
    v_engage_max: float = 16.7
    t_hyst: float = 1.0
    t_safe_stop_recover: float = 0.0   # opt-in (0 = off): see compute_guards


@dataclass(frozen=True, slots=True)
class SupervisorMemory:
    state: SupState = SupState.INIT
    t_in_state: float = 0.0
    t_healthy: float = 0.0          # H continuously ok
    t_recovered: float = 0.0        # H ok & c >= c_hi & n_fail = 0 continuously
    t_stopped: float = 0.0          # v < v_stop continuously
    fatal_latched: bool = False


@dataclass(frozen=True, slots=True)
class SupervisorInputs:
    health: Health
    driver: DriverInput
    v: float
    aeb_asserting: bool
    init_ready: bool = False
    init_failed: bool = False
    end_or_quit: bool = False
    recovery_failed: bool = False   # RECOVERY is deferred in the new stack -> always False
    hmi_rmf: bool = False           # DMS escalation requests a risk-mitigation manoeuvre
    hmi_disengage: bool = False     # DMS escalation requests a hand-back (R79 deactivation)


def compute_guards(inp: SupervisorInputs, mem: SupervisorMemory, dt: float,
                   cfg: SupervisorConfig) -> tuple[Guards, SupervisorMemory]:
    h = inp.health
    fatal = mem.fatal_latched or h.fatal
    t_healthy = mem.t_healthy + dt if h.ok else 0.0
    rec_ok = h.ok and h.lane_confidence >= cfg.c_hi and h.solver_fail_count == 0
    t_recovered = mem.t_recovered + dt if rec_ok else 0.0
    t_stopped = mem.t_stopped + dt if inp.v < cfg.v_stop else 0.0
    t_in_state = mem.t_in_state + dt
    h_ok = t_healthy >= cfg.t_hyst - 1e-9
    # Opt-in SAFE_STOP recovery. T11 (SAFE_STOP -> STANDBY) needs an explicit driver reset, which
    # an automated harness never sends, so a transient lane fault (e.g. one implausible lane
    # estimate while stopped) latched SAFE_STOP for the rest of the run. With
    # t_safe_stop_recover > 0 the reset is synthesised once health has been OK, lane confidence
    # >= c_hi and no solver failures have held CONTINUOUSLY for that long (hysteresis, default
    # suggestion 3 s > t_hyst). It only re-uses T11 (-> STANDBY, requires h_ok); re-engagement
    # still needs the normal engage_request + c_engage + v_engage_max conditions (T4), so
    # recovery is never more permissive than a fresh start. Any fault restarts the timer.
    auto_reset = (cfg.t_safe_stop_recover > 0.0 and mem.state is SupState.SAFE_STOP
                  and t_recovered >= cfg.t_safe_stop_recover - 1e-9)
    d = inp.driver
    g = Guards(
        end_or_quit=inp.end_or_quit,
        f_fatal=fatal,
        reset_and_restart=d.reset_and_restart,
        init_failed=inp.init_failed or t_in_state > cfg.t_init,
        init_ready=inp.init_ready,
        engage_request=d.engage_request,
        h_ok=h_ok,
        c_ge_engage=h.lane_confidence >= cfg.c_engage,
        v_le_engage=inp.v <= cfg.v_engage_max,
        aeb_asserting=inp.aeb_asserting,
        collision=h.collision,
        lane_age_gt_max=h.lane_age > cfg.t_lane_max,
        recovery_failed=inp.recovery_failed,
        frame_stall=h.frame_stall,
        f_rec=h.recoverable,
        c_lt_lo=h.lane_confidence < cfg.c_lo,
        n_fail_ge1=h.solver_fail_count >= 1,
        lane_age_gt=h.lane_age > cfg.t_lane,
        driver_disengage=d.disengage or d.takeover or inp.hmi_disengage,
        t_deg_exceeded=mem.state is SupState.DEGRADED and t_in_state >= cfg.t_deg_max - 1e-9,
        hmi_rmf=inp.hmi_rmf,
        n_fail_ge_max=h.solver_fail_count >= cfg.n_fail_max,
        recovered_held=t_recovered >= cfg.t_hyst - 1e-9,
        driver_takeover=d.takeover,
        stopped_held=t_stopped >= cfg.t_stop - 1e-9,
        reset_to_standby=d.reset_to_standby or auto_reset,
        loc_lost=h.loc_lost,
    )
    return g, replace(mem, t_in_state=t_in_state, t_healthy=t_healthy, t_recovered=t_recovered,
                      t_stopped=t_stopped, fatal_latched=fatal)


def supervisor_step(inp: SupervisorInputs, mem: SupervisorMemory, dt: float,
                    cfg: SupervisorConfig) -> tuple[SupState, Transition | None, Guards,
                                                    SupervisorMemory]:
    g, mem = compute_guards(inp, mem, dt, cfg)
    nxt, tr = step(mem.state, g)
    if tr is None:
        return nxt, None, g, mem
    fatal = mem.fatal_latched and tr.tid != "T12"          # reset clears the latch
    return nxt, tr, g, replace(mem, state=nxt, t_in_state=0.0, t_stopped=0.0,
                               t_recovered=0.0, fatal_latched=fatal)
