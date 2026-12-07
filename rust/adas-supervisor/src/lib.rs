//! Table-driven ADAS supervisor statechart and hysteresis timers.
//!
//! Direct Rust 2021 port of `adas/supervisor/statechart.py` and `adas/supervisor/supervisor.py`.
//!
//! Semantics:
//! - Transition guards are represented as static disjunctive normal form (DNF) data over
//!   [`GuardAtom`] literals so the table can be validated and exhaustively tested.
//! - At most one transition fires per tick; outgoing transitions of the active [`SupState`] are
//!   evaluated in ascending `priority` order and the first enabled transition fires.
//! - State-local timers (`t_in_state`, `t_stopped`, `t_recovered`) reset on every state change.
//! - `fatal_latched` persists across ticks even if monitors clear, until `T12`
//!   (`FAULT -> SHUTDOWN`) fires.

use std::collections::HashSet;
use std::fmt;

/// Supervisor finite-state machine states (`S0`..`S7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SupState {
    /// S0: Bootstrapping and self-checks.
    Init = 0,
    /// S1: Ready for engagement, vehicle under driver control.
    Standby = 1,
    /// S2: Nominal ADAS active control.
    Engaged = 2,
    /// S3: Reduced capability fallback; bounded by `t_deg_max`.
    Degraded = 3,
    /// S4: Minimum Risk Manoeuvre braking to standstill.
    Mrm = 4,
    /// S5: Standstill reached after MRM; requires explicit or auto-recovered reset.
    SafeStop = 5,
    /// S6: Latched fatal fault; exits only via `T12` (`reset_and_restart`) or `T13`.
    Fault = 6,
    /// S7: Terminal shutdown state.
    Shutdown = 7,
}

impl SupState {
    /// All eight supervisor states in numerical order (`S0`..`S7`).
    pub const ALL: [SupState; 8] = [
        SupState::Init,
        SupState::Standby,
        SupState::Engaged,
        SupState::Degraded,
        SupState::Mrm,
        SupState::SafeStop,
        SupState::Fault,
        SupState::Shutdown,
    ];

    /// Canonical uppercase name matching Python `SupState.value`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            SupState::Init => "INIT",
            SupState::Standby => "STANDBY",
            SupState::Engaged => "ENGAGED",
            SupState::Degraded => "DEGRADED",
            SupState::Mrm => "MRM",
            SupState::SafeStop => "SAFE_STOP",
            SupState::Fault => "FAULT",
            SupState::Shutdown => "SHUTDOWN",
        }
    }

    /// Numeric state code (`0..=7`) for CAN-FD / telemetry encoding.
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

impl fmt::Display for SupState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Boolean abstraction of one tick's supervisor inputs (computed by [`compute_guards`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Guards {
    /// Session termination or quit requested.
    pub end_or_quit: bool,
    /// Latched fatal monitor fault.
    pub f_fatal: bool,
    /// Driver/system reset-and-restart from `FAULT`.
    pub reset_and_restart: bool,
    /// An INIT step failed or `t_in_state > t_init`.
    pub init_failed: bool,
    /// All INIT preconditions succeeded.
    pub init_ready: bool,
    /// Driver requested ADAS engagement.
    pub engage_request: bool,
    /// All monitors OK continuously for `>= t_hyst`.
    pub h_ok: bool,
    /// Lane confidence `>= c_engage`.
    pub c_ge_engage: bool,
    /// Ego speed `<= v_engage_max`.
    pub v_le_engage: bool,
    /// AEB currently asserting (`PARTIAL`, `FULL`, or `HOLD`).
    pub aeb_asserting: bool,
    /// Collision detected (M8).
    pub collision: bool,
    /// Lane age `> t_lane_max`.
    pub lane_age_gt_max: bool,
    /// Recovery manoeuvre failed.
    pub recovery_failed: bool,
    /// Simulator/sensor frame stall watchdog triggered.
    pub frame_stall: bool,
    /// Recoverable monitor fault active.
    pub f_rec: bool,
    /// Lane confidence `< c_lo`.
    pub c_lt_lo: bool,
    /// Consecutive controller solver failures `>= 1`.
    pub n_fail_ge1: bool,
    /// Lane age `> t_lane`.
    pub lane_age_gt: bool,
    /// Driver disengaged, took over, or HMI requested hand-back.
    pub driver_disengage: bool,
    /// Time spent in `DEGRADED` reached `t_deg_max`.
    pub t_deg_exceeded: bool,
    /// Consecutive controller solver failures `>= n_fail_max`.
    pub n_fail_ge_max: bool,
    /// `h.is_ok() && c >= c_hi && n_fail == 0` held continuously for `>= t_hyst`.
    pub recovered_held: bool,
    /// Driver override / takeover detected.
    pub driver_takeover: bool,
    /// Ego speed `< v_stop` held continuously for `>= t_stop`.
    pub stopped_held: bool,
    /// Driver or opt-in auto-recovery requested `SAFE_STOP -> STANDBY`.
    pub reset_to_standby: bool,
    /// M9 localization integrity lost.
    pub loc_lost: bool,
    /// DMS escalation requested a risk-mitigation manoeuvre.
    pub hmi_rmf: bool,
}

/// Named atomic boolean predicate indexing a field of [`Guards`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuardAtom {
    EndOrQuit,
    FFatal,
    ResetAndRestart,
    InitFailed,
    InitReady,
    EngageRequest,
    HOk,
    CGeEngage,
    VLeEngage,
    AebAsserting,
    Collision,
    LaneAgeGtMax,
    RecoveryFailed,
    FrameStall,
    FRec,
    CLtLo,
    NFailGe1,
    LaneAgeGt,
    DriverDisengage,
    TDegExceeded,
    NFailGeMax,
    RecoveredHeld,
    DriverTakeover,
    StoppedHeld,
    ResetToStandby,
    LocLost,
    HmiRmf,
}

impl GuardAtom {
    /// Exhaustive list of all 27 guard atoms.
    pub const ALL: [GuardAtom; 27] = [
        GuardAtom::EndOrQuit,
        GuardAtom::FFatal,
        GuardAtom::ResetAndRestart,
        GuardAtom::InitFailed,
        GuardAtom::InitReady,
        GuardAtom::EngageRequest,
        GuardAtom::HOk,
        GuardAtom::CGeEngage,
        GuardAtom::VLeEngage,
        GuardAtom::AebAsserting,
        GuardAtom::Collision,
        GuardAtom::LaneAgeGtMax,
        GuardAtom::RecoveryFailed,
        GuardAtom::FrameStall,
        GuardAtom::FRec,
        GuardAtom::CLtLo,
        GuardAtom::NFailGe1,
        GuardAtom::LaneAgeGt,
        GuardAtom::DriverDisengage,
        GuardAtom::TDegExceeded,
        GuardAtom::NFailGeMax,
        GuardAtom::RecoveredHeld,
        GuardAtom::DriverTakeover,
        GuardAtom::StoppedHeld,
        GuardAtom::ResetToStandby,
        GuardAtom::LocLost,
        GuardAtom::HmiRmf,
    ];

    /// Canonical snake_case field name matching Python `GUARD_NAMES`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            GuardAtom::EndOrQuit => "end_or_quit",
            GuardAtom::FFatal => "f_fatal",
            GuardAtom::ResetAndRestart => "reset_and_restart",
            GuardAtom::InitFailed => "init_failed",
            GuardAtom::InitReady => "init_ready",
            GuardAtom::EngageRequest => "engage_request",
            GuardAtom::HOk => "h_ok",
            GuardAtom::CGeEngage => "c_ge_engage",
            GuardAtom::VLeEngage => "v_le_engage",
            GuardAtom::AebAsserting => "aeb_asserting",
            GuardAtom::Collision => "collision",
            GuardAtom::LaneAgeGtMax => "lane_age_gt_max",
            GuardAtom::RecoveryFailed => "recovery_failed",
            GuardAtom::FrameStall => "frame_stall",
            GuardAtom::FRec => "f_rec",
            GuardAtom::CLtLo => "c_lt_lo",
            GuardAtom::NFailGe1 => "n_fail_ge1",
            GuardAtom::LaneAgeGt => "lane_age_gt",
            GuardAtom::DriverDisengage => "driver_disengage",
            GuardAtom::TDegExceeded => "t_deg_exceeded",
            GuardAtom::NFailGeMax => "n_fail_ge_max",
            GuardAtom::RecoveredHeld => "recovered_held",
            GuardAtom::DriverTakeover => "driver_takeover",
            GuardAtom::StoppedHeld => "stopped_held",
            GuardAtom::ResetToStandby => "reset_to_standby",
            GuardAtom::LocLost => "loc_lost",
            GuardAtom::HmiRmf => "hmi_rmf",
        }
    }

    /// Evaluate this guard atom against a [`Guards`] snapshot.
    #[must_use]
    pub const fn eval(self, g: &Guards) -> bool {
        match self {
            GuardAtom::EndOrQuit => g.end_or_quit,
            GuardAtom::FFatal => g.f_fatal,
            GuardAtom::ResetAndRestart => g.reset_and_restart,
            GuardAtom::InitFailed => g.init_failed,
            GuardAtom::InitReady => g.init_ready,
            GuardAtom::EngageRequest => g.engage_request,
            GuardAtom::HOk => g.h_ok,
            GuardAtom::CGeEngage => g.c_ge_engage,
            GuardAtom::VLeEngage => g.v_le_engage,
            GuardAtom::AebAsserting => g.aeb_asserting,
            GuardAtom::Collision => g.collision,
            GuardAtom::LaneAgeGtMax => g.lane_age_gt_max,
            GuardAtom::RecoveryFailed => g.recovery_failed,
            GuardAtom::FrameStall => g.frame_stall,
            GuardAtom::FRec => g.f_rec,
            GuardAtom::CLtLo => g.c_lt_lo,
            GuardAtom::NFailGe1 => g.n_fail_ge1,
            GuardAtom::LaneAgeGt => g.lane_age_gt,
            GuardAtom::DriverDisengage => g.driver_disengage,
            GuardAtom::TDegExceeded => g.t_deg_exceeded,
            GuardAtom::NFailGeMax => g.n_fail_ge_max,
            GuardAtom::RecoveredHeld => g.recovered_held,
            GuardAtom::DriverTakeover => g.driver_takeover,
            GuardAtom::StoppedHeld => g.stopped_held,
            GuardAtom::ResetToStandby => g.reset_to_standby,
            GuardAtom::LocLost => g.loc_lost,
            GuardAtom::HmiRmf => g.hmi_rmf,
        }
    }
}

/// Positive or negated guard literal in a DNF clause.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GuardLit {
    /// Guard field being tested.
    pub atom: GuardAtom,
    /// When `true`, tests `!atom`.
    pub negated: bool,
}

impl GuardLit {
    /// Construct a positive literal (`atom`).
    #[must_use]
    pub const fn pos(atom: GuardAtom) -> Self {
        Self {
            atom,
            negated: false,
        }
    }

    /// Construct a negated literal (`!atom`).
    #[must_use]
    pub const fn neg(atom: GuardAtom) -> Self {
        Self {
            atom,
            negated: true,
        }
    }

    /// Evaluate this literal against `g`.
    #[must_use]
    pub const fn eval(self, g: &Guards) -> bool {
        let value = self.atom.eval(g);
        if self.negated {
            !value
        } else {
            value
        }
    }
}

/// One row of the table-driven supervisor statechart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transition {
    /// Transition identifier (e.g. `"T1"`, `"T6b"`, `"T13"`).
    pub tid: &'static str,
    /// States from which this transition may fire.
    pub sources: &'static [SupState],
    /// Destination state when the transition fires.
    pub target: SupState,
    /// Ascending evaluation order per source state (0 = highest priority).
    pub priority: u8,
    /// Disjunctive normal form: enabled if ANY clause has ALL literals true.
    pub guard: &'static [&'static [GuardLit]],
}

impl Transition {
    /// Return `true` if the DNF guard is satisfied by `g`.
    #[must_use]
    pub fn enabled(&self, g: &Guards) -> bool {
        self.guard
            .iter()
            .any(|clause| clause.iter().all(|lit| lit.eval(g)))
    }
}

const ALL_BUT_SHUTDOWN: &[SupState] = &[
    SupState::Init,
    SupState::Standby,
    SupState::Engaged,
    SupState::Degraded,
    SupState::Mrm,
    SupState::SafeStop,
    SupState::Fault,
];

const NOT_FAULT_SHUTDOWN: &[SupState] = &[
    SupState::Init,
    SupState::Standby,
    SupState::Engaged,
    SupState::Degraded,
    SupState::Mrm,
    SupState::SafeStop,
];

/// Supervisor statechart transition table v2 (`STATE_CONTROL_DESIGN.md §3.2`).
pub const TABLE: [Transition; 16] = [
    Transition {
        tid: "T13",
        sources: ALL_BUT_SHUTDOWN,
        target: SupState::Shutdown,
        priority: 0,
        guard: &[&[GuardLit::pos(GuardAtom::EndOrQuit)]],
    },
    Transition {
        tid: "T1",
        sources: NOT_FAULT_SHUTDOWN,
        target: SupState::Fault,
        priority: 1,
        guard: &[&[GuardLit::pos(GuardAtom::FFatal)]],
    },
    Transition {
        tid: "T12",
        sources: &[SupState::Fault],
        target: SupState::Shutdown,
        priority: 1,
        guard: &[&[GuardLit::pos(GuardAtom::ResetAndRestart)]],
    },
    Transition {
        tid: "T3",
        sources: &[SupState::Init],
        target: SupState::Fault,
        priority: 2,
        guard: &[&[GuardLit::pos(GuardAtom::InitFailed)]],
    },
    Transition {
        tid: "T2",
        sources: &[SupState::Init],
        target: SupState::Standby,
        priority: 3,
        guard: &[&[GuardLit::pos(GuardAtom::InitReady)]],
    },
    Transition {
        tid: "T4",
        sources: &[SupState::Standby],
        target: SupState::Engaged,
        priority: 2,
        guard: &[&[
            GuardLit::pos(GuardAtom::EngageRequest),
            GuardLit::pos(GuardAtom::HOk),
            GuardLit::pos(GuardAtom::CGeEngage),
            GuardLit::pos(GuardAtom::VLeEngage),
            GuardLit::neg(GuardAtom::AebAsserting),
        ]],
    },
    Transition {
        tid: "T6b",
        sources: &[SupState::Engaged, SupState::Degraded],
        target: SupState::Mrm,
        priority: 2,
        guard: &[&[GuardLit::pos(GuardAtom::Collision)]],
    },
    Transition {
        tid: "T6",
        sources: &[SupState::Engaged],
        target: SupState::Mrm,
        priority: 3,
        guard: &[
            &[GuardLit::pos(GuardAtom::LaneAgeGtMax)],
            &[GuardLit::pos(GuardAtom::RecoveryFailed)],
            &[GuardLit::pos(GuardAtom::FrameStall)],
            &[GuardLit::pos(GuardAtom::LocLost)],
            &[GuardLit::pos(GuardAtom::HmiRmf)],
        ],
    },
    Transition {
        tid: "T5",
        sources: &[SupState::Engaged],
        target: SupState::Degraded,
        priority: 4,
        guard: &[
            &[GuardLit::pos(GuardAtom::FRec)],
            &[GuardLit::pos(GuardAtom::CLtLo)],
            &[GuardLit::pos(GuardAtom::NFailGe1)],
            &[GuardLit::pos(GuardAtom::LaneAgeGt)],
        ],
    },
    Transition {
        tid: "T7",
        sources: &[SupState::Engaged],
        target: SupState::Standby,
        priority: 5,
        guard: &[&[GuardLit::pos(GuardAtom::DriverDisengage)]],
    },
    Transition {
        tid: "T9",
        sources: &[SupState::Degraded],
        target: SupState::Mrm,
        priority: 3,
        guard: &[
            &[GuardLit::pos(GuardAtom::TDegExceeded)],
            &[GuardLit::pos(GuardAtom::LaneAgeGtMax)],
            &[GuardLit::pos(GuardAtom::NFailGeMax)],
            &[GuardLit::pos(GuardAtom::FrameStall)],
            &[GuardLit::pos(GuardAtom::LocLost)],
            &[GuardLit::pos(GuardAtom::HmiRmf)],
        ],
    },
    Transition {
        tid: "T14",
        sources: &[SupState::Degraded],
        target: SupState::Standby,
        priority: 4,
        guard: &[&[GuardLit::pos(GuardAtom::DriverDisengage)]],
    },
    Transition {
        tid: "T8",
        sources: &[SupState::Degraded],
        target: SupState::Engaged,
        priority: 5,
        guard: &[&[GuardLit::pos(GuardAtom::RecoveredHeld)]],
    },
    Transition {
        tid: "T15",
        sources: &[SupState::Mrm],
        target: SupState::Standby,
        priority: 2,
        guard: &[&[GuardLit::pos(GuardAtom::DriverTakeover)]],
    },
    Transition {
        tid: "T10",
        sources: &[SupState::Mrm],
        target: SupState::SafeStop,
        priority: 3,
        guard: &[&[GuardLit::pos(GuardAtom::StoppedHeld)]],
    },
    Transition {
        tid: "T11",
        sources: &[SupState::SafeStop],
        target: SupState::Standby,
        priority: 2,
        guard: &[&[
            GuardLit::pos(GuardAtom::ResetToStandby),
            GuardLit::pos(GuardAtom::HOk),
        ]],
    },
];

/// Return outgoing transitions of `state` sorted by ascending `priority`.
#[must_use]
pub fn outgoing(state: SupState, table: &[Transition]) -> Vec<&Transition> {
    let mut out: Vec<&Transition> = table
        .iter()
        .filter(|t| t.sources.contains(&state))
        .collect();
    out.sort_by_key(|t| t.priority);
    out
}

/// Evaluate one statechart tick against the canonical [`TABLE`].
#[must_use]
pub fn step(state: SupState, guards: &Guards) -> (SupState, Option<&'static Transition>) {
    step_with_table(state, guards, &TABLE)
}

/// Evaluate one statechart tick against an arbitrary transition `table`.
#[must_use]
pub fn step_with_table<'a>(
    state: SupState,
    guards: &Guards,
    table: &'a [Transition],
) -> (SupState, Option<&'a Transition>) {
    for tr in outgoing(state, table) {
        if tr.enabled(guards) {
            return (tr.target, Some(tr));
        }
    }
    (state, None)
}

/// Validate structural invariants of a transition table.
///
/// An empty vector means valid. Checks:
/// - unique priority per source state,
/// - no self-loops,
/// - `SHUTDOWN` is terminal (no outgoing transitions),
/// - no empty DNF clauses (always true),
/// - every [`GuardAtom`] is referenced at least once.
#[must_use]
pub fn validate_table(table: &[Transition]) -> Vec<String> {
    let mut problems = Vec::new();
    for state in SupState::ALL {
        let out = outgoing(state, table);
        let mut seen_pri = HashSet::new();
        for tr in &out {
            if !seen_pri.insert(tr.priority) {
                problems.push(format!(
                    "priority tie in {}: priority {}",
                    state.as_str(),
                    tr.priority
                ));
            }
        }
    }
    let mut used = HashSet::new();
    for tr in table {
        if tr.sources.contains(&tr.target) {
            problems.push(format!("{}: self-loop", tr.tid));
        }
        if tr.sources.contains(&SupState::Shutdown) {
            problems.push(format!("{}: leaves SHUTDOWN", tr.tid));
        }
        for clause in tr.guard {
            if clause.is_empty() {
                problems.push(format!("{}: empty clause (always true)", tr.tid));
            }
            for lit in *clause {
                used.insert(lit.atom);
            }
        }
    }
    for atom in GuardAtom::ALL {
        if !used.contains(&atom) {
            problems.push(format!("unused guard '{}'", atom.name()));
        }
    }
    problems
}

/// States reachable from `state` in one tick under unconstrained guards (includes `state` itself).
#[must_use]
pub fn successors(state: SupState, table: &[Transition]) -> HashSet<SupState> {
    let mut set = HashSet::new();
    set.insert(state);
    for tr in outgoing(state, table) {
        set.insert(tr.target);
    }
    set
}

/// Aggregated runtime monitor health consumed by [`compute_guards`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Health {
    /// Fatal monitor fault active this tick.
    pub fatal: bool,
    /// Recoverable monitor fault active this tick.
    pub recoverable: bool,
    /// Simulator/sensor frame stall watchdog triggered.
    pub frame_stall: bool,
    /// Collision detected (M8).
    pub collision: bool,
    /// Age of latest valid lane estimate `[s]`.
    pub lane_age: f64,
    /// Latest plausible lane confidence `[0, 1]`.
    pub lane_confidence: f64,
    /// Consecutive controller solver failures.
    pub solver_fail_count: u32,
    /// Localization integrity lost (M9).
    pub loc_lost: bool,
}

impl Default for Health {
    fn default() -> Self {
        Self {
            fatal: false,
            recoverable: false,
            frame_stall: false,
            collision: false,
            lane_age: 0.0,
            lane_confidence: 1.0,
            solver_fail_count: 0,
            loc_lost: false,
        }
    }
}

impl Health {
    /// Return `true` when no monitor fault flag is set (matches Python `Health.ok`).
    #[must_use]
    pub const fn is_ok(&self) -> bool {
        !(self.fatal || self.recoverable || self.frame_stall || self.collision || self.loc_lost)
    }
}

/// Driver control inputs consumed by the supervisor.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DriverInput {
    /// Request to engage ADAS from `STANDBY`.
    pub engage_request: bool,
    /// Explicit driver disengagement request.
    pub disengage: bool,
    /// Driver torque/pedal override.
    pub takeover: bool,
    /// Explicit reset from `SAFE_STOP` to `STANDBY`.
    pub reset_to_standby: bool,
    /// Explicit reset from `FAULT` to `SHUTDOWN`.
    pub reset_and_restart: bool,
}

/// Timing and threshold parameters for the supervisor (`adas/supervisor/supervisor.py`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupervisorConfig {
    /// Nominal lane-age threshold for `DEGRADED` `[s]`.
    pub t_lane: f64,
    /// Severe lane-age threshold for `MRM` `[s]`.
    pub t_lane_max: f64,
    /// Maximum continuous time in `DEGRADED` before `MRM` `[s]`.
    pub t_deg_max: f64,
    /// Minimum lane confidence required to engage (`T4`).
    pub c_engage: f64,
    /// Lane confidence threshold required to recover from `DEGRADED` (`T8`).
    pub c_hi: f64,
    /// Lane confidence threshold below which `ENGAGED` degrades (`T5`).
    pub c_lo: f64,
    /// Consecutive solver failure count triggering `DEGRADED -> MRM` (`T9`).
    pub n_fail_max: u32,
    /// Standstill speed threshold `[m/s]`.
    pub v_stop: f64,
    /// Continuous standstill duration for `MRM -> SAFE_STOP` (`T10`) `[s]`.
    pub t_stop: f64,
    /// Maximum `INIT` duration before `T3` fault `[s]`.
    pub t_init: f64,
    /// Maximum ego speed allowed for engagement (`T4`) `[m/s]`.
    pub v_engage_max: f64,
    /// Continuous healthy hysteresis duration (`T4`, `T8`, `T11`) `[s]`.
    pub t_hyst: f64,
    /// Opt-in continuous recovery duration for `SAFE_STOP -> STANDBY` (`0.0` = disabled) `[s]`.
    pub t_safe_stop_recover: f64,
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            t_lane: 0.15,
            t_lane_max: 1.0,
            t_deg_max: 10.0,
            c_engage: 0.7,
            c_hi: 0.6,
            c_lo: 0.4,
            n_fail_max: 3,
            v_stop: 0.1,
            t_stop: 0.5,
            t_init: 5.0,
            v_engage_max: 16.7,
            t_hyst: 1.0,
            t_safe_stop_recover: 0.0,
        }
    }
}

/// Persistent supervisor state and timers carried across ticks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupervisorMemory {
    /// Active supervisor state.
    pub state: SupState,
    /// Time spent in the current state `[s]`.
    pub t_in_state: f64,
    /// Continuous duration with `health.is_ok()` `[s]`.
    pub t_healthy: f64,
    /// Continuous duration with `health.is_ok() && confidence >= c_hi && solver_fail == 0` `[s]`.
    pub t_recovered: f64,
    /// Continuous duration with `v < v_stop` `[s]`.
    pub t_stopped: f64,
    /// Latched fatal fault flag (cleared only on `T12`).
    pub fatal_latched: bool,
}

impl Default for SupervisorMemory {
    fn default() -> Self {
        Self {
            state: SupState::Init,
            t_in_state: 0.0,
            t_healthy: 0.0,
            t_recovered: 0.0,
            t_stopped: 0.0,
            fatal_latched: false,
        }
    }
}

/// One tick's external inputs to [`supervisor_step`].
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct SupervisorInputs {
    /// Aggregated monitor health verdict.
    pub health: Health,
    /// Driver command flags.
    pub driver: DriverInput,
    /// Ego longitudinal speed `[m/s]`.
    pub v: f64,
    /// Whether AEB is currently asserting.
    pub aeb_asserting: bool,
    /// Initialization checks completed successfully.
    pub init_ready: bool,
    /// Initialization check failed.
    pub init_failed: bool,
    /// Session end or quit requested.
    pub end_or_quit: bool,
    /// Recovery manoeuvre failed.
    pub recovery_failed: bool,
    /// DMS escalation requests a risk-mitigation manoeuvre.
    pub hmi_rmf: bool,
    /// DMS escalation requests a hand-back deactivation.
    pub hmi_disengage: bool,
}

/// Output of one [`supervisor_step`] evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupervisorStepResult {
    /// Active state after evaluating the transition table.
    pub state: SupState,
    /// Transition that fired on this tick, if any.
    pub transition: Option<&'static Transition>,
    /// Guards evaluated on this tick.
    pub guards: Guards,
    /// Updated supervisor memory for the next tick.
    pub memory: SupervisorMemory,
}

/// Update supervisor timers with current-tick inputs and compute [`Guards`].
#[must_use]
pub fn compute_guards(
    inp: &SupervisorInputs,
    mem: &SupervisorMemory,
    dt: f64,
    cfg: &SupervisorConfig,
) -> (Guards, SupervisorMemory) {
    let h = &inp.health;
    let fatal = mem.fatal_latched || h.fatal;
    let t_healthy = if h.is_ok() { mem.t_healthy + dt } else { 0.0 };
    let rec_ok = h.is_ok() && h.lane_confidence >= cfg.c_hi && h.solver_fail_count == 0;
    let t_recovered = if rec_ok { mem.t_recovered + dt } else { 0.0 };
    let t_stopped = if inp.v < cfg.v_stop {
        mem.t_stopped + dt
    } else {
        0.0
    };
    let t_in_state = mem.t_in_state + dt;
    let h_ok = t_healthy >= cfg.t_hyst - 1e-9;
    let auto_reset = cfg.t_safe_stop_recover > 0.0
        && mem.state == SupState::SafeStop
        && t_recovered >= cfg.t_safe_stop_recover - 1e-9;
    let d = &inp.driver;

    let guards = Guards {
        end_or_quit: inp.end_or_quit,
        f_fatal: fatal,
        reset_and_restart: d.reset_and_restart,
        init_failed: inp.init_failed || t_in_state > cfg.t_init,
        init_ready: inp.init_ready,
        engage_request: d.engage_request,
        h_ok,
        c_ge_engage: h.lane_confidence >= cfg.c_engage,
        v_le_engage: inp.v <= cfg.v_engage_max,
        aeb_asserting: inp.aeb_asserting,
        collision: h.collision,
        lane_age_gt_max: h.lane_age > cfg.t_lane_max,
        recovery_failed: inp.recovery_failed,
        frame_stall: h.frame_stall,
        f_rec: h.recoverable,
        c_lt_lo: h.lane_confidence < cfg.c_lo,
        n_fail_ge1: h.solver_fail_count >= 1,
        lane_age_gt: h.lane_age > cfg.t_lane,
        driver_disengage: d.disengage || d.takeover || inp.hmi_disengage,
        t_deg_exceeded: mem.state == SupState::Degraded && t_in_state >= cfg.t_deg_max - 1e-9,
        n_fail_ge_max: h.solver_fail_count >= cfg.n_fail_max,
        recovered_held: t_recovered >= cfg.t_hyst - 1e-9,
        driver_takeover: d.takeover,
        stopped_held: t_stopped >= cfg.t_stop - 1e-9,
        reset_to_standby: d.reset_to_standby || auto_reset,
        loc_lost: h.loc_lost,
        hmi_rmf: inp.hmi_rmf,
    };

    let next_mem = SupervisorMemory {
        state: mem.state,
        t_in_state,
        t_healthy,
        t_recovered,
        t_stopped,
        fatal_latched: fatal,
    };
    (guards, next_mem)
}

/// Advance the supervisor by one tick (`dt` `[s]`).
#[must_use]
pub fn supervisor_step(
    inp: &SupervisorInputs,
    mem: &SupervisorMemory,
    dt: f64,
    cfg: &SupervisorConfig,
) -> SupervisorStepResult {
    let (guards, updated) = compute_guards(inp, mem, dt, cfg);
    let (next_state, transition) = step(updated.state, &guards);
    let memory = match transition {
        None => updated,
        Some(tr) => SupervisorMemory {
            state: next_state,
            t_in_state: 0.0,
            t_healthy: updated.t_healthy,
            t_recovered: 0.0,
            t_stopped: 0.0,
            fatal_latched: updated.fatal_latched && tr.tid != "T12",
        },
    };
    SupervisorStepResult {
        state: next_state,
        transition,
        guards,
        memory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 0.05;

    fn all_true_guards() -> Guards {
        Guards {
            end_or_quit: true,
            f_fatal: true,
            reset_and_restart: true,
            init_failed: true,
            init_ready: true,
            engage_request: true,
            h_ok: true,
            c_ge_engage: true,
            v_le_engage: true,
            aeb_asserting: true,
            collision: true,
            lane_age_gt_max: true,
            recovery_failed: true,
            frame_stall: true,
            f_rec: true,
            c_lt_lo: true,
            n_fail_ge1: true,
            lane_age_gt: true,
            driver_disengage: true,
            t_deg_exceeded: true,
            n_fail_ge_max: true,
            recovered_held: true,
            driver_takeover: true,
            stopped_held: true,
            reset_to_standby: true,
            loc_lost: true,
            hmi_rmf: true,
        }
    }

    fn nominal_input() -> SupervisorInputs {
        SupervisorInputs {
            health: Health {
                lane_confidence: 0.9,
                ..Health::default()
            },
            v: 10.0,
            ..SupervisorInputs::default()
        }
    }

    fn drive_to_engaged(cfg: &SupervisorConfig) -> SupervisorMemory {
        let mut mem = SupervisorMemory::default();
        let mut init_inp = nominal_input();
        init_inp.init_ready = true;
        let res = supervisor_step(&init_inp, &mem, DT, cfg);
        assert_eq!(res.state, SupState::Standby);
        assert_eq!(res.transition.map(|t| t.tid), Some("T2"));
        mem = res.memory;

        for _ in 0..20 {
            mem = supervisor_step(&nominal_input(), &mem, DT, cfg).memory;
        }
        let mut eng_inp = nominal_input();
        eng_inp.driver.engage_request = true;
        let res = supervisor_step(&eng_inp, &mem, DT, cfg);
        assert_eq!(res.state, SupState::Engaged);
        assert_eq!(res.transition.map(|t| t.tid), Some("T4"));
        res.memory
    }

    #[test]
    fn canonical_table_is_valid() {
        let problems = validate_table(&TABLE);
        assert!(problems.is_empty(), "unexpected table problems: {problems:?}");
    }

    #[test]
    fn validator_catches_priority_tie_self_loop_shutdown_exit_and_empty_clause() {
        let mut bad = TABLE.to_vec();
        bad.push(Transition {
            tid: "TX_TIE",
            sources: &[SupState::Mrm],
            target: SupState::Standby,
            priority: 2,
            guard: &[&[GuardLit::pos(GuardAtom::DriverTakeover)]],
        });
        bad.push(Transition {
            tid: "TX_LOOP",
            sources: &[SupState::Standby],
            target: SupState::Standby,
            priority: 9,
            guard: &[&[]],
        });
        bad.push(Transition {
            tid: "TX_SHUT",
            sources: &[SupState::Shutdown],
            target: SupState::Init,
            priority: 0,
            guard: &[&[GuardLit::pos(GuardAtom::InitReady)]],
        });
        let probs = validate_table(&bad);
        assert!(probs.iter().any(|p| p.contains("priority tie in MRM")));
        assert!(probs.iter().any(|p| p.contains("TX_LOOP: self-loop")));
        assert!(probs.iter().any(|p| p.contains("TX_LOOP: empty clause")));
        assert!(probs.iter().any(|p| p.contains("TX_SHUT: leaves SHUTDOWN")));
    }

    #[test]
    fn all_16_transitions_fire_as_specified() {
        // T13: any non-SHUTDOWN -> SHUTDOWN
        for s in SupState::ALL {
            let g = Guards {
                end_or_quit: true,
                ..Guards::default()
            };
            let (nxt, tr) = step(s, &g);
            if s == SupState::Shutdown {
                assert_eq!(nxt, SupState::Shutdown);
                assert!(tr.is_none());
            } else {
                assert_eq!(nxt, SupState::Shutdown);
                assert_eq!(tr.map(|t| t.tid), Some("T13"));
            }
        }

        // T1: non-FAULT, non-SHUTDOWN -> FAULT
        for s in NOT_FAULT_SHUTDOWN {
            let g = Guards {
                f_fatal: true,
                ..Guards::default()
            };
            let (nxt, tr) = step(*s, &g);
            assert_eq!(nxt, SupState::Fault);
            assert_eq!(tr.map(|t| t.tid), Some("T1"));
        }

        // T12: FAULT -> SHUTDOWN
        let (nxt, tr) = step(
            SupState::Fault,
            &Guards {
                reset_and_restart: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Shutdown);
        assert_eq!(tr.map(|t| t.tid), Some("T12"));

        // T3: INIT -> FAULT
        let (nxt, tr) = step(
            SupState::Init,
            &Guards {
                init_failed: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Fault);
        assert_eq!(tr.map(|t| t.tid), Some("T3"));

        // T2: INIT -> STANDBY
        let (nxt, tr) = step(
            SupState::Init,
            &Guards {
                init_ready: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Standby);
        assert_eq!(tr.map(|t| t.tid), Some("T2"));

        // T4: STANDBY -> ENGAGED (blocked by AEB)
        let mut g_t4 = Guards {
            engage_request: true,
            h_ok: true,
            c_ge_engage: true,
            v_le_engage: true,
            ..Guards::default()
        };
        let (nxt, tr) = step(SupState::Standby, &g_t4);
        assert_eq!(nxt, SupState::Engaged);
        assert_eq!(tr.map(|t| t.tid), Some("T4"));
        g_t4.aeb_asserting = true;
        assert_eq!(step(SupState::Standby, &g_t4), (SupState::Standby, None));

        // T6b: ENGAGED / DEGRADED -> MRM on collision
        let g_col = Guards {
            collision: true,
            ..Guards::default()
        };
        for s in [SupState::Engaged, SupState::Degraded] {
            let (nxt, tr) = step(s, &g_col);
            assert_eq!(nxt, SupState::Mrm);
            assert_eq!(tr.map(|t| t.tid), Some("T6b"));
        }
        assert_eq!(step(SupState::Standby, &g_col), (SupState::Standby, None));

        // T6: ENGAGED -> MRM (all 5 clauses)
        for g in [
            Guards {
                lane_age_gt_max: true,
                ..Guards::default()
            },
            Guards {
                recovery_failed: true,
                ..Guards::default()
            },
            Guards {
                frame_stall: true,
                ..Guards::default()
            },
            Guards {
                loc_lost: true,
                ..Guards::default()
            },
            Guards {
                hmi_rmf: true,
                ..Guards::default()
            },
        ] {
            let (nxt, tr) = step(SupState::Engaged, &g);
            assert_eq!(nxt, SupState::Mrm);
            assert_eq!(tr.map(|t| t.tid), Some("T6"));
        }

        // T5: ENGAGED -> DEGRADED (all 4 clauses)
        for g in [
            Guards {
                f_rec: true,
                ..Guards::default()
            },
            Guards {
                c_lt_lo: true,
                ..Guards::default()
            },
            Guards {
                n_fail_ge1: true,
                ..Guards::default()
            },
            Guards {
                lane_age_gt: true,
                ..Guards::default()
            },
        ] {
            let (nxt, tr) = step(SupState::Engaged, &g);
            assert_eq!(nxt, SupState::Degraded);
            assert_eq!(tr.map(|t| t.tid), Some("T5"));
        }

        // T7: ENGAGED -> STANDBY
        let (nxt, tr) = step(
            SupState::Engaged,
            &Guards {
                driver_disengage: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Standby);
        assert_eq!(tr.map(|t| t.tid), Some("T7"));

        // T9: DEGRADED -> MRM (all 6 clauses)
        for g in [
            Guards {
                t_deg_exceeded: true,
                ..Guards::default()
            },
            Guards {
                lane_age_gt_max: true,
                ..Guards::default()
            },
            Guards {
                n_fail_ge_max: true,
                ..Guards::default()
            },
            Guards {
                frame_stall: true,
                ..Guards::default()
            },
            Guards {
                loc_lost: true,
                ..Guards::default()
            },
            Guards {
                hmi_rmf: true,
                ..Guards::default()
            },
        ] {
            let (nxt, tr) = step(SupState::Degraded, &g);
            assert_eq!(nxt, SupState::Mrm);
            assert_eq!(tr.map(|t| t.tid), Some("T9"));
        }

        // T14: DEGRADED -> STANDBY
        let (nxt, tr) = step(
            SupState::Degraded,
            &Guards {
                driver_disengage: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Standby);
        assert_eq!(tr.map(|t| t.tid), Some("T14"));

        // T8: DEGRADED -> ENGAGED
        let (nxt, tr) = step(
            SupState::Degraded,
            &Guards {
                recovered_held: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Engaged);
        assert_eq!(tr.map(|t| t.tid), Some("T8"));

        // T15: MRM -> STANDBY
        let (nxt, tr) = step(
            SupState::Mrm,
            &Guards {
                driver_takeover: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Standby);
        assert_eq!(tr.map(|t| t.tid), Some("T15"));

        // T10: MRM -> SAFE_STOP
        let (nxt, tr) = step(
            SupState::Mrm,
            &Guards {
                stopped_held: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::SafeStop);
        assert_eq!(tr.map(|t| t.tid), Some("T10"));

        // T11: SAFE_STOP -> STANDBY (requires both reset_to_standby and h_ok)
        let (nxt, tr) = step(
            SupState::SafeStop,
            &Guards {
                reset_to_standby: true,
                h_ok: false,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::SafeStop);
        assert!(tr.is_none());

        let (nxt, tr) = step(
            SupState::SafeStop,
            &Guards {
                reset_to_standby: true,
                h_ok: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Standby);
        assert_eq!(tr.map(|t| t.tid), Some("T11"));
    }

    #[test]
    fn safety_invariants_hold() {
        // MRM and SAFE_STOP can never transition directly to ENGAGED
        assert!(!successors(SupState::Mrm, &TABLE).contains(&SupState::Engaged));
        assert!(!successors(SupState::SafeStop, &TABLE).contains(&SupState::Engaged));
        let mut g = all_true_guards();
        g.end_or_quit = false;
        assert_ne!(step(SupState::Mrm, &g).0, SupState::Engaged);

        // FAULT exits only via reset_and_restart or end_or_quit
        let fault_succ = successors(SupState::Fault, &TABLE);
        assert_eq!(fault_succ.len(), 2);
        assert!(fault_succ.contains(&SupState::Fault));
        assert!(fault_succ.contains(&SupState::Shutdown));
        g.reset_and_restart = false;
        assert_eq!(step(SupState::Fault, &g), (SupState::Fault, None));

        // SHUTDOWN is terminal even with every guard true
        assert_eq!(
            step(SupState::Shutdown, &all_true_guards()),
            (SupState::Shutdown, None)
        );

        // Priority: T15 overrides T10 in MRM; T3 overrides T2 in INIT
        let (nxt, tr) = step(
            SupState::Mrm,
            &Guards {
                driver_takeover: true,
                stopped_held: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Standby);
        assert_eq!(tr.map(|t| t.tid), Some("T15"));

        let (nxt, tr) = step(
            SupState::Init,
            &Guards {
                init_failed: true,
                init_ready: true,
                ..Guards::default()
            },
        );
        assert_eq!(nxt, SupState::Fault);
        assert_eq!(tr.map(|t| t.tid), Some("T3"));

        // Liveness: SHUTDOWN reachable from every state
        for s0 in SupState::ALL {
            let mut seen = HashSet::new();
            let mut frontier = vec![s0];
            seen.insert(s0);
            while let Some(cur) = frontier.pop() {
                for nxt in successors(cur, &TABLE) {
                    if seen.insert(nxt) {
                        frontier.push(nxt);
                    }
                }
            }
            assert!(seen.contains(&SupState::Shutdown));
        }
    }

    #[test]
    fn supervisor_timers_hysteresis_and_latches() {
        let cfg = SupervisorConfig::default();

        // Init timeout -> FAULT
        let mut mem = SupervisorMemory::default();
        for _ in 0..102 {
            mem = supervisor_step(&nominal_input(), &mem, DT, &cfg).memory;
        }
        assert_eq!(mem.state, SupState::Fault);

        // Degraded -> recover with hysteresis
        let mut mem = drive_to_engaged(&cfg);
        let mut low_conf = nominal_input();
        low_conf.health.lane_confidence = 0.3;
        mem = supervisor_step(&low_conf, &mem, DT, &cfg).memory;
        assert_eq!(mem.state, SupState::Degraded);
        for _ in 0..19 {
            mem = supervisor_step(&nominal_input(), &mem, DT, &cfg).memory;
        }
        assert_eq!(mem.state, SupState::Degraded);
        mem = supervisor_step(&nominal_input(), &mem, DT, &cfg).memory;
        assert_eq!(mem.state, SupState::Engaged);

        // MRM -> SAFE_STOP -> STANDBY with opt-in auto recovery
        let cfg_auto = SupervisorConfig {
            t_safe_stop_recover: 1.5,
            ..SupervisorConfig::default()
        };
        let mut mem = drive_to_engaged(&cfg_auto);
        let mut stall = nominal_input();
        stall.health.frame_stall = true;
        mem = supervisor_step(&stall, &mem, DT, &cfg_auto).memory;
        assert_eq!(mem.state, SupState::Mrm);
        let mut stopped = nominal_input();
        stopped.v = 0.0;
        for _ in 0..10 {
            mem = supervisor_step(&stopped, &mem, DT, &cfg_auto).memory;
        }
        assert_eq!(mem.state, SupState::SafeStop);
        for _ in 0..30 {
            mem = supervisor_step(&stopped, &mem, DT, &cfg_auto).memory;
        }
        assert_eq!(mem.state, SupState::Standby);

        // Fatal latch survives monitor clearing and clears on T12
        let mut mem = drive_to_engaged(&cfg);
        let mut fatal_inp = nominal_input();
        fatal_inp.health.fatal = true;
        mem = supervisor_step(&fatal_inp, &mem, DT, &cfg).memory;
        assert_eq!(mem.state, SupState::Fault);
        assert!(mem.fatal_latched);
        for _ in 0..20 {
            mem = supervisor_step(&nominal_input(), &mem, DT, &cfg).memory;
            assert_eq!(mem.state, SupState::Fault);
            assert!(mem.fatal_latched);
        }
        let mut reset_inp = nominal_input();
        reset_inp.driver.reset_and_restart = true;
        let res = supervisor_step(&reset_inp, &mem, DT, &cfg);
        assert_eq!(res.state, SupState::Shutdown);
        assert_eq!(res.transition.map(|t| t.tid), Some("T12"));
        assert!(!res.memory.fatal_latched);
    }
}
