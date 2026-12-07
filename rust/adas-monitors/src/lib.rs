//! Runtime safety monitors M1–M9, fault latches, and health aggregation.
//!
//! Direct Rust 2021 port of `adas/safety/monitors.py` (M1–M8 + frame-stall watchdog) and
//! `adas/safety/loc_monitor.py` (M9 localization integrity monitor), plus severity classification
//! and fault latch aggregation.
//!
//! All monitor steps are pure functions over logged inputs and immutable/explicit memory structs,
//! making every safety verdict deterministically replayable offline.

use std::fmt;

/// Severity level for monitor verdicts and aggregated health.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    /// All monitors nominal.
    Ok,
    /// Recoverable degradation or watchdog/localization fault (`DEGRADED` / `MRM`).
    Recoverable,
    /// Fatal safety violation requiring latched `FAULT` state.
    Fatal,
}

impl Severity {
    /// Canonical uppercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Severity::Ok => "OK",
            Severity::Recoverable => "RECOVERABLE",
            Severity::Fatal => "FATAL",
        }
    }
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Identifier for each runtime safety monitor channel (`M1`..`M9` plus frame-stall watchdog).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MonitorId {
    /// M1: Camera image / snapshot frame synchronization.
    M1FrameSync = 0,
    /// M2: Lane measurement freshness (age).
    M2LaneAge = 1,
    /// M3: Lane validity and geometric plausibility.
    M3LanePlausibility = 2,
    /// M4: Controller solver convergence counter.
    M4Solver = 3,
    /// M5: Control-loop compute overrun counter.
    M5Overrun = 4,
    /// M6: Unhandled stage exception.
    M6Exception = 5,
    /// M7: Actuator command finiteness and physical envelope plausibility.
    M7CommandPlausibility = 6,
    /// M8: Collision contact detection.
    M8Collision = 7,
    /// M9: Localization integrity monitor (NIS, covariance, age, curvature, reject, bias/CUSUM).
    M9Localization = 8,
    /// Simulator/sensor frame-stall watchdog.
    FrameStall = 9,
}

impl MonitorId {
    /// Unique bitmask bit for [`FaultLatches`].
    #[must_use]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    /// Short monitor code string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            MonitorId::M1FrameSync => "M1",
            MonitorId::M2LaneAge => "M2",
            MonitorId::M3LanePlausibility => "M3",
            MonitorId::M4Solver => "M4",
            MonitorId::M5Overrun => "M5",
            MonitorId::M6Exception => "M6",
            MonitorId::M7CommandPlausibility => "M7",
            MonitorId::M8Collision => "M8",
            MonitorId::M9Localization => "M9",
            MonitorId::FrameStall => "STALL",
        }
    }
}

impl fmt::Display for MonitorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Latched fault flags across monitor ticks until explicitly cleared.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FaultLatches {
    mask: u16,
    fatal_latched: bool,
    recoverable_latched: bool,
}

impl FaultLatches {
    /// Create empty (unlatched) fault latches.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mask: 0,
            fatal_latched: false,
            recoverable_latched: false,
        }
    }

    /// Latch a specific monitor channel with the given severity.
    pub fn latch(&mut self, id: MonitorId, severity: Severity) {
        if severity == Severity::Ok {
            return;
        }
        self.mask |= id.bit();
        match severity {
            Severity::Fatal => self.fatal_latched = true,
            Severity::Recoverable => self.recoverable_latched = true,
            Severity::Ok => {}
        }
    }

    /// Update latches from a [`Health`] verdict and its diagnostic reasons.
    pub fn record_health(&mut self, health: &Health) {
        if health.fatal {
            self.fatal_latched = true;
        }
        if health.recoverable || health.frame_stall || health.collision || health.loc_lost {
            self.recoverable_latched = true;
        }
        if health.frame_stall {
            self.mask |= MonitorId::FrameStall.bit();
        }
        if health.collision {
            self.mask |= MonitorId::M8Collision.bit();
        }
        if health.loc_lost {
            self.mask |= MonitorId::M9Localization.bit();
        }
        for reason in &health.reasons {
            if reason.starts_with("M1") {
                self.mask |= MonitorId::M1FrameSync.bit();
            } else if reason.starts_with("M2") {
                self.mask |= MonitorId::M2LaneAge.bit();
            } else if reason.starts_with("M3") {
                self.mask |= MonitorId::M3LanePlausibility.bit();
            } else if reason.starts_with("M4") {
                self.mask |= MonitorId::M4Solver.bit();
            } else if reason.starts_with("M5") {
                self.mask |= MonitorId::M5Overrun.bit();
            } else if reason.starts_with("M6") {
                self.mask |= MonitorId::M6Exception.bit();
            } else if reason.starts_with("M7") {
                self.mask |= MonitorId::M7CommandPlausibility.bit();
            } else if reason.starts_with("M8") {
                self.mask |= MonitorId::M8Collision.bit();
            } else if reason.starts_with("M9") {
                self.mask |= MonitorId::M9Localization.bit();
            } else if reason.as_str() == "frame stall" {
                self.mask |= MonitorId::FrameStall.bit();
            }
        }
    }

    /// Return `true` if `id` has been latched since the last clear.
    #[must_use]
    pub const fn is_latched(&self, id: MonitorId) -> bool {
        (self.mask & id.bit()) != 0
    }

    /// Raw latched bitmask.
    #[must_use]
    pub const fn mask(&self) -> u16 {
        self.mask
    }

    /// Return `true` if any fatal fault is latched.
    #[must_use]
    pub const fn is_fatal(&self) -> bool {
        self.fatal_latched
    }

    /// Return `true` if any recoverable fault is latched.
    #[must_use]
    pub const fn is_recoverable(&self) -> bool {
        self.recoverable_latched
    }

    /// Highest latched severity.
    #[must_use]
    pub const fn severity(&self) -> Severity {
        if self.fatal_latched {
            Severity::Fatal
        } else if self.recoverable_latched {
            Severity::Recoverable
        } else {
            Severity::Ok
        }
    }

    /// Clear recoverable latch state while preserving any latched fatal fault.
    pub fn clear_recoverable(&mut self) {
        self.recoverable_latched = false;
        if !self.fatal_latched {
            self.mask = 0;
        }
    }

    /// Clear all latched faults (called on explicit reset / restart).
    pub fn clear_all(&mut self) {
        self.mask = 0;
        self.fatal_latched = false;
        self.recoverable_latched = false;
    }
}

/// Physical vehicle actuator limits checked by monitor M7 (`adas/core/types.py::VehicleParams`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleLimits {
    /// Road-wheel steering limit `[rad]`.
    pub delta_max: f64,
    /// Maximum drive acceleration `[m/s^2]`.
    pub a_max: f64,
    /// Tyre-road friction coefficient `[-]`.
    pub mu: f64,
}

impl Default for VehicleLimits {
    fn default() -> Self {
        Self {
            delta_max: 0.6,
            a_max: 3.0,
            mu: 0.9,
        }
    }
}

/// Ego-lane estimate relative to the vehicle (`adas/core/types.py::LaneEstimate`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaneEstimate {
    /// Lateral offset of vehicle from lane centre `[m]`, `> 0` right.
    pub e_y: f64,
    /// Heading error `[rad]`.
    pub e_psi: f64,
    /// Lane centre curvature at the vehicle `[1/m]`.
    pub kappa: f64,
    /// Lane width `[m]`.
    pub width: f64,
    /// Confidence in `[0, 1]`.
    pub confidence: f64,
    /// Measurement timestamp `[s]`.
    pub t_meas: f64,
    /// Whether perception produced a valid lane fit.
    pub valid: bool,
}

/// Actuator command checked by monitor M7 (`adas/core/types.py::ActuatorCmd`).
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct ActuatorCmd {
    /// Road-wheel steering command `[rad]`.
    pub delta: f64,
    /// Longitudinal acceleration command `[m/s^2]`.
    pub accel: f64,
}

/// Configuration thresholds for runtime monitors M1–M8 (`adas/safety/monitors.py`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonitorConfig {
    /// M1: consecutive frame mismatch ticks before recoverable fault (`desync > n_desync`).
    pub n_desync: u32,
    /// M1: consecutive frame mismatch ticks before fatal fault (`desync > n_desync_fatal`).
    pub n_desync_fatal: u32,
    /// M2: maximum lane measurement age `[s]`.
    pub t_lane: f64,
    /// M3: low-confidence reference threshold.
    pub c_lo: f64,
    /// M3: maximum plausible lane curvature `|kappa|` `[1/m]` (`R >= 10 m`).
    pub kappa_max: f64,
    /// M3: maximum plausible `|e_y| / lane.width`.
    pub e_y_max_frac: f64,
    /// M3: maximum plausible `|e_psi|` `[rad]`.
    pub e_psi_max: f64,
    /// M5: consecutive compute overruns before recoverable fault (`overrun >= n_overrun`).
    pub n_overrun: u32,
    /// Frame-stall watchdog timeout `[s]`.
    pub t_stall: f64,
}

impl Default for MonitorConfig {
    fn default() -> Self {
        Self {
            n_desync: 2,
            n_desync_fatal: 20,
            t_lane: 0.15,
            c_lo: 0.4,
            kappa_max: 0.1,
            e_y_max_frac: 1.0,
            e_psi_max: 0.6,
            n_overrun: 3,
            t_stall: 0.15,
        }
    }
}

/// Persistent counters carried across ticks for monitors M1–M8.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct MonitorMemory {
    /// Consecutive frame-desync ticks (M1).
    pub desync: u32,
    /// Consecutive compute overrun ticks (M5).
    pub overrun: u32,
    /// Consecutive controller solver failure ticks (M4).
    pub solver_fail: u32,
    /// Timestamp of the last non-negative simulator snapshot frame.
    pub t_last_frame: Option<f64>,
}

/// One tick's inputs to [`monitor_step`] (`adas/safety/monitors.py::MonitorInputs`).
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorInputs {
    /// Current tick timestamp `[s]`.
    pub t: f64,
    /// Latest camera image frame sequence id.
    pub frame_image: i64,
    /// Latest simulator/vehicle snapshot frame sequence id (`< 0` = no new frame arrived).
    pub frame_snapshot: i64,
    /// Current lane estimate, if available.
    pub lane: Option<LaneEstimate>,
    /// Whether the lateral/longitudinal solver converged on this tick.
    pub solver_ok: bool,
    /// Measured tick compute duration `[s]`.
    pub compute_time: f64,
    /// Nominal tick period `[s]`.
    pub dt: f64,
    /// Most recent actuator command emitted to the plant.
    pub last_cmd: Option<ActuatorCmd>,
    /// M8 collision flag.
    pub collision: bool,
    /// M6 exception message if any pipeline stage failed.
    pub exception: Option<String>,
    /// Whether the M6 exception is fatal (`true`) or recoverable (`false`).
    pub exception_fatal: bool,
}

/// Aggregated monitor health output consumed by the supervisor (`adas/core/types.py::Health`).
#[derive(Debug, Clone, PartialEq)]
pub struct Health {
    /// Fatal monitor violation.
    pub fatal: bool,
    /// Recoverable monitor violation.
    pub recoverable: bool,
    /// Frame-stall watchdog triggered.
    pub frame_stall: bool,
    /// Collision detected (M8).
    pub collision: bool,
    /// Age of latest valid lane estimate `[s]` (`f64::INFINITY` if missing/invalid).
    pub lane_age: f64,
    /// Latest plausible lane confidence `[0, 1]`.
    pub lane_confidence: f64,
    /// Consecutive controller solver failures (M4).
    pub solver_fail_count: u32,
    /// Localization integrity lost (M9).
    pub loc_lost: bool,
    /// Human-readable monitor reason codes triggered this tick.
    pub reasons: Vec<String>,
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
            reasons: Vec::new(),
        }
    }
}

impl Health {
    /// Return `true` when all monitors report nominal operation (matches Python `Health.ok`).
    #[must_use]
    pub const fn is_ok(&self) -> bool {
        !(self.fatal || self.recoverable || self.frame_stall || self.collision || self.loc_lost)
    }

    /// Classify this health snapshot into a [`Severity`] level.
    #[must_use]
    pub const fn severity(&self) -> Severity {
        if self.fatal {
            Severity::Fatal
        } else if self.recoverable || self.frame_stall || self.collision || self.loc_lost {
            Severity::Recoverable
        } else {
            Severity::Ok
        }
    }
}

/// M3 lane plausibility check (`adas/safety/monitors.py::lane_plausible`).
#[must_use]
pub fn lane_plausible(lane: &LaneEstimate, cfg: &MonitorConfig) -> bool {
    let finite = lane.e_y.is_finite()
        && lane.e_psi.is_finite()
        && lane.kappa.is_finite()
        && lane.width.is_finite()
        && lane.confidence.is_finite();
    if !finite {
        return false;
    }
    lane.kappa.abs() <= cfg.kappa_max
        && lane.width > 0.0
        && lane.e_y.abs() <= cfg.e_y_max_frac * lane.width
        && lane.e_psi.abs() <= cfg.e_psi_max
}

/// M7 command plausibility check (`adas/safety/monitors.py::command_status`).
///
/// Returns `(fatal, recoverable)`: non-finite values are fatal; out-of-envelope values are
/// recoverable.
#[must_use]
pub fn command_status(cmd: Option<&ActuatorCmd>, limits: &VehicleLimits) -> (bool, bool) {
    let Some(c) = cmd else {
        return (false, false);
    };
    if !(c.delta.is_finite() && c.accel.is_finite()) {
        return (true, false);
    }
    let out = c.delta.abs() > limits.delta_max + 1e-9
        || c.accel < -limits.mu * 9.81 - 1e-9
        || c.accel > limits.a_max + 1e-9;
    (false, out)
}

/// Evaluate runtime monitors M1–M8 and the frame-stall watchdog for one tick.
#[must_use]
pub fn monitor_step(
    inp: &MonitorInputs,
    mem: &MonitorMemory,
    limits: &VehicleLimits,
    cfg: &MonitorConfig,
) -> (Health, MonitorMemory) {
    let mut reasons = Vec::new();
    let mut fatal = false;
    let mut rec = false;

    // M1: frame synchronization
    let desync = if inp.frame_image != inp.frame_snapshot {
        mem.desync.saturating_add(1)
    } else {
        0
    };
    if desync > cfg.n_desync_fatal {
        fatal = true;
        reasons.push("M1 persistent desync".to_string());
    } else if desync > cfg.n_desync {
        rec = true;
        reasons.push("M1 desync".to_string());
    }

    // M2 + M3: lane age, validity, and geometric plausibility
    let (lane_age, mut conf) = match &inp.lane {
        Some(lane) if lane.valid => {
            let age = if lane.t_meas.is_finite() {
                inp.t - lane.t_meas
            } else {
                f64::INFINITY
            };
            let mut c = if lane.confidence.is_finite() {
                lane.confidence
            } else {
                0.0
            };
            if !lane_plausible(lane, cfg) {
                rec = true;
                c = 0.0;
                reasons.push("M3 implausible lane".to_string());
            }
            (age, c)
        }
        _ => {
            reasons.push("M3 no lane".to_string());
            (f64::INFINITY, 0.0)
        }
    };
    if lane_age > cfg.t_lane {
        rec = true;
        reasons.push("M2 lane age".to_string());
    }

    // M4: solver convergence counter
    let solver_fail = if inp.solver_ok {
        0
    } else {
        mem.solver_fail.saturating_add(1)
    };
    if solver_fail > 0 {
        reasons.push(format!("M4 solver fail x{solver_fail}"));
    }

    // M5: compute overrun
    let overrun = if inp.compute_time > inp.dt {
        mem.overrun.saturating_add(1)
    } else {
        0
    };
    if overrun >= cfg.n_overrun {
        rec = true;
        reasons.push("M5 overrun".to_string());
    }

    // M6: stage exception
    if let Some(exc) = &inp.exception {
        fatal = fatal || inp.exception_fatal;
        rec = rec || !inp.exception_fatal;
        reasons.push(format!("M6 {exc}"));
    }

    // M7: command plausibility
    let (c_fatal, c_rec) = command_status(inp.last_cmd.as_ref(), limits);
    if c_fatal || c_rec {
        fatal = fatal || c_fatal;
        rec = rec || c_rec;
        reasons.push("M7 command".to_string());
    }

    // Frame-stall watchdog
    let t_last = match mem.t_last_frame {
        Some(prev) if inp.frame_snapshot < 0 => prev,
        _ => inp.t,
    };
    let stall = inp.t - t_last > cfg.t_stall;
    if stall {
        reasons.push("frame stall".to_string());
    }

    // M8: collision
    if inp.collision {
        reasons.push("M8 collision".to_string());
    }

    // Guard confidence clamp consistency (mirrors Python assigning 0.0 on implausible/no lane)
    if !conf.is_finite() {
        conf = 0.0;
    }

    let health = Health {
        fatal,
        recoverable: rec,
        frame_stall: stall,
        collision: inp.collision,
        lane_age,
        lane_confidence: conf,
        solver_fail_count: solver_fail,
        loc_lost: false,
        reasons,
    };
    let next_mem = MonitorMemory {
        desync,
        overrun,
        solver_fail,
        t_last_frame: Some(t_last),
    };
    (health, next_mem)
}

// ---------------------------------------------------------------------------
// Monitor M9: Localization Integrity (`adas/safety/loc_monitor.py`)
// ---------------------------------------------------------------------------

/// Exact `scipy.stats.chi2.ppf(0.999, dof)` table for `dof = 1..=40`.
const CHI2_PPF_999: [f64; 40] = [
    10.827_566_171,
    13.815_510_558,
    16.266_236_196,
    18.466_826_953,
    20.515_005_652,
    22.457_744_485,
    24.321_886_348,
    26.124_481_558,
    27.877_164_871,
    29.588_298_445,
    31.264_133_620,
    32.909_490_407,
    34.528_178_975,
    36.123_273_680,
    37.697_298_218,
    39.252_354_791,
    40.790_216_707,
    42.312_396_332,
    43.820_195_965,
    45.314_746_618,
    46.797_038_042,
    48.267_942_291,
    49.728_232_466,
    51.178_597_777,
    52.619_655_776,
    54.051_962_389,
    55.476_020_206,
    56.892_285_393,
    58.301_173_490,
    59.703_064_304,
    61.098_306_081,
    62.487_219_057,
    63.870_098_522,
    65.247_217_461,
    66.618_828_844,
    67.985_167_626,
    69.346_452_496,
    70.702_887_412,
    72.054_662_952,
    73.401_957_519,
];

/// Standard normal quantile (`Phi^-1(p)`) via Acklam's rational approximation (`< 4e-9` error).
fn normal_ppf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Upper chi-squared quantile (`chi2.ppf(p, dof)`).
///
/// Uses an exact lookup table for `p == 0.999` with `dof in 1..=40` and falls back to the
/// Wilson–Hilferty cube-root approximation for larger `dof` or custom `p`.
#[must_use]
pub fn chi2_ppf(p: f64, dof: u32) -> f64 {
    if dof == 0 {
        return 0.0;
    }
    if (p - 0.999).abs() < 1e-12 && (1..=40).contains(&dof) {
        return CHI2_PPF_999[(dof - 1) as usize];
    }
    let d = f64::from(dof);
    let z = normal_ppf(p);
    let k = 2.0 / (9.0 * d);
    let base = (1.0 - k + z * k.sqrt()).max(0.0);
    d * base * base * base
}

/// Single EKF measurement update record consumed by monitor M9.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocUpdate {
    /// Whether the EKF gating accepted this update.
    pub accepted: bool,
    /// Normalized innovation squared (NIS) statistic.
    pub nis: f64,
    /// Measurement degrees of freedom.
    pub dof: u32,
    /// Optional landmark ID (`Some` for landmark updates).
    pub lid: Option<u32>,
    /// Optional normalized innovation `(nu_rho, nu_beta)`.
    pub nu: Option<(f64, f64)>,
    /// Landmark range `rho` `[m]` (used as `1.0 / rho` bearing weight).
    pub rho: f64,
}

/// Configuration for monitor M9 (`adas/safety/loc_monitor.py::LocMonitorConfig`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocMonitorConfig {
    /// Rolling window size for NIS and landmark rejection checks.
    pub n_window: usize,
    /// Tail probability for chi-squared NIS alarm threshold.
    pub p_alarm: f64,
    /// Minimum samples required before NIS, reject, or bias verdicts can alarm.
    pub n_min: usize,
    /// `k` in `k`-of-`n` persistence for windowed NIS verdict.
    pub nis_k: usize,
    /// `n` in `k`-of-`n` persistence for windowed NIS verdict.
    pub nis_n: usize,
    /// Lateral standard-deviation limit `[m]`.
    pub sigma_ey_max: f64,
    /// Longitudinal station standard-deviation limit `[m]`.
    pub sigma_s_max: f64,
    /// Maximum allowed age since last accepted update `[s]`.
    pub t_update_max: f64,
    /// Map vs camera curvature mismatch threshold `[1/m]`.
    pub kappa_mismatch: f64,
    /// `k` in `k`-of-`n` curvature mismatch verdict.
    pub mismatch_k: usize,
    /// `n` in `k`-of-`n` curvature mismatch verdict.
    pub mismatch_n: usize,
    /// Maximum allowed landmark rejection fraction in rolling window.
    pub reject_ratio_max: f64,
    /// Continuous degraded duration before `lost` trips `[s]`.
    pub t_loc_lost: f64,
    /// Rolling window for signed landmark residual bias check `[s]`.
    pub bias_window_s: f64,
    /// Maximum `|z|` for signed residual bias check.
    pub bias_z_max: f64,
    /// Consecutive ticks above `bias_z_max` to trip bias check.
    pub bias_k: usize,
    /// CUSUM allowance per landmark update `[sigma]`.
    pub cusum_k: f64,
    /// CUSUM alarm threshold.
    pub cusum_h: f64,
    /// CUSUM hysteresis release fraction.
    pub cusum_release: f64,
    /// Short-window step-bias duration (`0.0` disables) `[s]`.
    pub bias_short_s: f64,
    /// Short-window step-bias `|z|` threshold.
    pub bias_short_z: f64,
}

impl Default for LocMonitorConfig {
    fn default() -> Self {
        Self {
            n_window: 20,
            p_alarm: 0.999,
            n_min: 8,
            nis_k: 11,
            nis_n: 11,
            sigma_ey_max: 0.10,
            sigma_s_max: 1.0,
            t_update_max: 0.3,
            kappa_mismatch: 0.0015,
            mismatch_k: 5,
            mismatch_n: 8,
            reject_ratio_max: 0.5,
            t_loc_lost: 0.7,
            bias_window_s: 1.0,
            bias_z_max: 5.0,
            bias_k: 2,
            cusum_k: 0.25,
            cusum_h: 24.0,
            cusum_release: 0.5,
            bias_short_s: 0.3,
            bias_short_z: 4.5,
        }
    }
}

impl LocMonitorConfig {
    /// Validate configuration invariants (`1 <= nis_k <= nis_n`).
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.nis_k == 0 || self.nis_k > self.nis_n {
            return Err("require 1 <= nis_k <= nis_n");
        }
        Ok(())
    }
}

/// One tick's inputs to monitor M9 (`adas/safety/loc_monitor.py::LocMonitorInputs`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocMonitorInputs<'a> {
    /// Current tick timestamp `[s]`.
    pub t: f64,
    /// EKF updates produced during this tick.
    pub updates: &'a [LocUpdate],
    /// Estimated longitudinal station variance `[m^2]`.
    pub var_s: f64,
    /// Estimated lateral offset variance `[m^2]`.
    pub var_ey: f64,
    /// Timestamp of the latest accepted EKF update `[s]`.
    pub t_last_update: Option<f64>,
    /// Prior map curvature `[1/m]`.
    pub kappa_map: Option<f64>,
    /// Camera-estimated lane curvature `[1/m]`.
    pub kappa_cam: Option<f64>,
    /// Map curvature spread tolerance within station uncertainty `[1/m]`.
    pub kappa_tol: f64,
}

/// Monitor M9 localization health output (`adas/safety/loc_monitor.py::LocHealth`).
#[derive(Debug, Clone, PartialEq)]
pub struct LocHealth {
    /// True if any M9 sub-check failed.
    pub degraded: bool,
    /// True if `degraded` has persisted for `>= t_loc_lost`.
    pub lost: bool,
    /// Windowed NIS persistence verdict.
    pub nis_ok: bool,
    /// Covariance bound verdict.
    pub cov_ok: bool,
    /// Update-age freshness verdict.
    pub age_ok: bool,
    /// Map vs camera curvature consistency verdict.
    pub kappa_ok: bool,
    /// Landmark acceptance ratio verdict.
    pub reject_ok: bool,
    /// Signed residual / CUSUM / short-window bias verdict.
    pub bias_ok: bool,
    /// Sum of NIS values in the current window.
    pub nis_window: f64,
    /// Triggered M9 reason tags (`"M9:nis"`, `"M9:cov"`, ..., `"M9:lost"`).
    pub reasons: Vec<String>,
}

/// Persistent rolling windows and latches for monitor M9.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct LocMonitorMemory {
    /// Recent accepted `(nis, dof)` samples.
    pub nis_window: Vec<(f64, u32)>,
    /// Recent landmark acceptance booleans.
    pub landmark_window: Vec<bool>,
    /// Recent curvature mismatch booleans (`true` = mismatch).
    pub kappa_window: Vec<bool>,
    /// Timestamp when continuous degradation began.
    pub t_deg_start: Option<f64>,
    /// Per-tick windowed NIS pass flags, oldest first.
    pub nis_flags: Vec<bool>,
    /// Recent signed landmark residuals `(t, nu_rho, nu_beta, 1/rho)`.
    pub residuals: Vec<(f64, f64, f64, f64)>,
    /// Consecutive ticks with signed-residual `|z| > bias_z_max`.
    pub bias_run: usize,
    /// Two-sided CUSUM state `(s_plus, s_minus, alarm_latched)`.
    pub cusum: (f64, f64, bool),
}

fn sd(var: f64) -> f64 {
    if var.is_finite() && var >= 0.0 {
        var.sqrt()
    } else {
        f64::INFINITY
    }
}

fn keep_last<T>(items: &mut Vec<T>, n: usize) {
    if items.len() > n {
        let drop_cnt = items.len() - n;
        items.drain(0..drop_cnt);
    }
}

fn bias_z(res: &[(f64, f64, f64, f64)], n_min: usize) -> f64 {
    if res.len() < n_min {
        return 0.0;
    }
    let sum_rho: f64 = res.iter().map(|r| r.1).sum();
    let z_rho = sum_rho.abs() / (res.len() as f64).sqrt();
    let w2: f64 = res.iter().map(|r| r.3 * r.3).sum();
    let z_beta = if w2 > 0.0 {
        let sum_beta: f64 = res.iter().map(|r| r.2 * r.3).sum();
        sum_beta.abs() / w2.sqrt()
    } else {
        0.0
    };
    z_rho.max(z_beta)
}

fn short_bias(res: &[(f64, f64, f64, f64)], t: f64, cfg: &LocMonitorConfig) -> bool {
    if cfg.bias_short_s <= 0.0 {
        return false;
    }
    let cutoff = t - cfg.bias_short_s - 1e-9;
    let mut count = 0usize;
    let mut sum = 0.0;
    for r in res {
        if r.0 >= cutoff {
            sum += r.1;
            count += 1;
        }
    }
    count >= 4 && (sum.abs() / (count as f64).sqrt()) > cfg.bias_short_z
}

/// Evaluate monitor M9 (localization integrity) for one tick.
#[must_use]
pub fn loc_monitor_step(
    inp: &LocMonitorInputs<'_>,
    mem: &LocMonitorMemory,
    cfg: &LocMonitorConfig,
) -> (LocHealth, LocMonitorMemory) {
    let mut nis_win = mem.nis_window.clone();
    let mut lm_win = mem.landmark_window.clone();
    let mut kap_win = mem.kappa_window.clone();

    for u in inp.updates {
        if u.accepted && !u.nis.is_nan() {
            nis_win.push((u.nis, u.dof));
        }
        if u.lid.is_some() {
            lm_win.push(u.accepted);
        }
    }
    if let Some((km, kc)) = inp
        .kappa_map
        .zip(inp.kappa_cam)
        .filter(|(km, kc)| km.is_finite() && kc.is_finite())
    {
        kap_win.push((km - kc).abs() > cfg.kappa_mismatch + inp.kappa_tol);
    }
    keep_last(&mut nis_win, cfg.n_window);
    keep_last(&mut lm_win, cfg.n_window);
    keep_last(&mut kap_win, cfg.mismatch_n);

    // Windowed NIS check and k-of-n tick persistence
    let nis_total: f64 = nis_win.iter().map(|(n, _)| *n).sum();
    let dof_total: u32 = nis_win.iter().map(|(_, d)| *d).sum();
    let nis_test_ok = nis_win.len() < cfg.n_min
        || dof_total == 0
        || nis_total <= chi2_ppf(cfg.p_alarm, dof_total);
    let mut nis_flags = mem.nis_flags.clone();
    nis_flags.push(nis_test_ok);
    keep_last(&mut nis_flags, cfg.nis_n);
    let nis_fails = nis_flags.iter().filter(|&&ok| !ok).count();
    let nis_ok = nis_fails < cfg.nis_k;

    // Covariance and update age
    let cov_ok = sd(inp.var_ey) <= cfg.sigma_ey_max && sd(inp.var_s) <= cfg.sigma_s_max;
    let age_ok = inp
        .t_last_update
        .is_some_and(|t_last| inp.t - t_last <= cfg.t_update_max);

    // Curvature mismatch k-of-n
    let kap_mismatches = kap_win.iter().filter(|&&m| m).count();
    let kappa_ok = kap_win.len() < cfg.mismatch_n || kap_mismatches < cfg.mismatch_k;

    // Landmark rejection ratio
    let lm_rejected = lm_win.iter().filter(|&&acc| !acc).count();
    let reject_ok = lm_win.len() < cfg.n_min
        || (lm_rejected as f64) <= cfg.reject_ratio_max * (lm_win.len() as f64);

    // Signed residuals + two-sided CUSUM + short-window step bias
    let mut residuals: Vec<(f64, f64, f64, f64)> = mem
        .residuals
        .iter()
        .copied()
        .filter(|r| r.0 > inp.t - cfg.bias_window_s)
        .collect();
    for u in inp.updates {
        let Some((nu_rho, nu_beta)) = u.nu else {
            continue;
        };
        if u.accepted && u.rho > 0.0 && u.rho.is_finite() {
            residuals.push((inp.t, nu_rho, nu_beta, 1.0 / u.rho));
        }
    }
    let bias_run = if bias_z(&residuals, cfg.n_min) > cfg.bias_z_max {
        mem.bias_run + 1
    } else {
        0
    };
    let (mut up, mut dn, on) = mem.cusum;
    for u in inp.updates {
        let Some((nu_rho, _)) = u.nu else {
            continue;
        };
        if u.accepted && nu_rho.is_finite() {
            up = (up + nu_rho - cfg.cusum_k).max(0.0);
            dn = (dn - nu_rho - cfg.cusum_k).max(0.0);
        }
    }
    let threshold = if on {
        cfg.cusum_h * cfg.cusum_release
    } else {
        cfg.cusum_h
    };
    let cusum_alarm = up.max(dn) > threshold;
    let cusum = (up, dn, cusum_alarm);

    let bias_ok = bias_run < cfg.bias_k && !cusum_alarm && !short_bias(&residuals, inp.t, cfg);

    let degraded = !(nis_ok && cov_ok && age_ok && kappa_ok && reject_ok && bias_ok);
    let t_deg_start = if !degraded {
        None
    } else {
        Some(mem.t_deg_start.unwrap_or(inp.t))
    };
    let lost = degraded && t_deg_start.is_some_and(|start| inp.t - start >= cfg.t_loc_lost);

    let mut reasons = Vec::new();
    for (ok, tag) in [
        (nis_ok, "M9:nis"),
        (cov_ok, "M9:cov"),
        (age_ok, "M9:age"),
        (kappa_ok, "M9:kappa"),
        (reject_ok, "M9:reject"),
        (bias_ok, "M9:bias"),
    ] {
        if !ok {
            reasons.push(tag.to_string());
        }
    }
    if lost {
        reasons.push("M9:lost".to_string());
    }

    let health = LocHealth {
        degraded,
        lost,
        nis_ok,
        cov_ok,
        age_ok,
        kappa_ok,
        reject_ok,
        bias_ok,
        nis_window: nis_total,
        reasons,
    };
    let next_mem = LocMonitorMemory {
        nis_window: nis_win,
        landmark_window: lm_win,
        kappa_window: kap_win,
        t_deg_start,
        nis_flags,
        residuals,
        bias_run,
        cusum,
    };
    (health, next_mem)
}

/// Aggregate M1–M8 [`Health`] with optional M9 [`LocHealth`] and update [`FaultLatches`].
#[must_use]
pub fn aggregate_health(
    m1_m8: &Health,
    m9: Option<&LocHealth>,
    latches: &mut FaultLatches,
) -> Health {
    let mut combined = m1_m8.clone();
    if let Some(loc) = m9 {
        combined.loc_lost = combined.loc_lost || loc.lost;
        combined.reasons.extend(loc.reasons.iter().cloned());
    }
    latches.record_health(&combined);
    combined
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 0.05;

    fn nominal_lane(t: f64) -> LaneEstimate {
        LaneEstimate {
            e_y: 0.0,
            e_psi: 0.0,
            kappa: 0.0,
            width: 3.5,
            confidence: 0.9,
            t_meas: t,
            valid: true,
        }
    }

    fn nominal_inputs(t: f64) -> MonitorInputs {
        MonitorInputs {
            t,
            frame_image: 1,
            frame_snapshot: 1,
            lane: Some(nominal_lane(t)),
            solver_ok: true,
            compute_time: 0.01,
            dt: DT,
            last_cmd: Some(ActuatorCmd {
                delta: 0.0,
                accel: 0.0,
            }),
            collision: false,
            exception: None,
            exception_fatal: false,
        }
    }

    #[test]
    fn nominal_tick_is_ok() {
        let (h, _) = monitor_step(
            &nominal_inputs(0.0),
            &MonitorMemory::default(),
            &VehicleLimits::default(),
            &MonitorConfig::default(),
        );
        assert!(h.is_ok());
        assert_eq!(h.severity(), Severity::Ok);
        assert!((h.lane_confidence - 0.9).abs() < 1e-12);
        assert!(h.reasons.is_empty());
    }

    #[test]
    fn m1_desync_escalates_to_fatal_then_clears() {
        let cfg = MonitorConfig::default();
        let limits = VehicleLimits::default();
        let mut mem = MonitorMemory::default();
        let mut last_health = Health::default();

        for step_idx in 0..=cfg.n_desync_fatal {
            let mut inp = nominal_inputs(f64::from(step_idx) * DT);
            inp.frame_image = 0;
            let (h, next) = monitor_step(&inp, &mem, &limits, &cfg);
            mem = next;
            if step_idx == 0 {
                assert!(!h.recoverable);
                assert!(!h.fatal);
            } else if step_idx == cfg.n_desync {
                assert!(h.recoverable);
                assert!(!h.fatal);
            }
            last_health = h;
        }
        assert!(last_health.fatal);
        assert_eq!(last_health.severity(), Severity::Fatal);

        // Monitor clears once frames match again; FaultLatches retains fatal.
        let mut latches = FaultLatches::new();
        latches.record_health(&last_health);
        let (h_ok, mem_ok) = monitor_step(&nominal_inputs(2.0), &mem, &limits, &cfg);
        assert_eq!(mem_ok.desync, 0);
        assert!(!h_ok.fatal);
        assert!(latches.is_fatal());
        assert!(latches.is_latched(MonitorId::M1FrameSync));
    }

    #[test]
    fn m2_m3_lane_age_missing_and_implausible() {
        let cfg = MonitorConfig::default();
        let limits = VehicleLimits::default();
        let mem = MonitorMemory::default();

        // Stale lane (M2)
        let mut inp = nominal_inputs(1.0);
        inp.lane = Some(nominal_lane(0.5));
        let (h, _) = monitor_step(&inp, &mem, &limits, &cfg);
        assert!(h.recoverable);
        assert!((h.lane_age - 0.5).abs() < 1e-12);

        // Missing lane (M3 + M2)
        let mut inp = nominal_inputs(1.0);
        inp.lane = None;
        let (h, _) = monitor_step(&inp, &mem, &limits, &cfg);
        assert!(h.recoverable);
        assert!(h.lane_age.is_infinite());
        assert!(h.lane_confidence.abs() < 1e-12);

        // Implausible lane variants
        let bad_lanes = [
            LaneEstimate {
                kappa: 0.5,
                ..nominal_lane(0.0)
            },
            LaneEstimate {
                kappa: f64::NAN,
                ..nominal_lane(0.0)
            },
            LaneEstimate {
                e_y: 9.0,
                ..nominal_lane(0.0)
            },
            LaneEstimate {
                e_psi: 1.2,
                ..nominal_lane(0.0)
            },
            LaneEstimate {
                width: -1.0,
                ..nominal_lane(0.0)
            },
        ];
        for bad in bad_lanes {
            let mut inp = nominal_inputs(0.0);
            inp.lane = Some(bad);
            let (h, _) = monitor_step(&inp, &mem, &limits, &cfg);
            assert!(h.recoverable);
            assert!(h.lane_confidence.abs() < 1e-12);
        }
    }

    #[test]
    fn m4_m5_m6_m7_m8_and_stall() {
        let cfg = MonitorConfig::default();
        let limits = VehicleLimits::default();

        // M4 + M5
        let mut mem = MonitorMemory::default();
        let mut last = Health::default();
        for k in 1..=3u32 {
            let mut inp = nominal_inputs(f64::from(k) * DT);
            inp.solver_ok = false;
            inp.compute_time = 0.06;
            let (h, next) = monitor_step(&inp, &mem, &limits, &cfg);
            assert_eq!(h.solver_fail_count, k);
            mem = next;
            last = h;
        }
        assert!(last.recoverable);
        let (h_clear, _) = monitor_step(&nominal_inputs(0.2), &mem, &limits, &cfg);
        assert_eq!(h_clear.solver_fail_count, 0);
        assert!(h_clear.is_ok());

        // M6 recoverable vs fatal
        let mut exc_rec = nominal_inputs(0.0);
        exc_rec.exception = Some("perception: boom".to_string());
        let (h, _) = monitor_step(&exc_rec, &MonitorMemory::default(), &limits, &cfg);
        assert!(h.recoverable);
        assert!(!h.fatal);

        let mut exc_fat = nominal_inputs(0.0);
        exc_fat.exception = Some("control: boom".to_string());
        exc_fat.exception_fatal = true;
        let (h, _) = monitor_step(&exc_fat, &MonitorMemory::default(), &limits, &cfg);
        assert!(h.fatal);

        // M7 NaN -> fatal; out-of-envelope -> recoverable
        let mut cmd_nan = nominal_inputs(0.0);
        cmd_nan.last_cmd = Some(ActuatorCmd {
            delta: f64::NAN,
            accel: 0.0,
        });
        let (h, _) = monitor_step(&cmd_nan, &MonitorMemory::default(), &limits, &cfg);
        assert!(h.fatal);

        let mut cmd_hi = nominal_inputs(0.0);
        cmd_hi.last_cmd = Some(ActuatorCmd {
            delta: 0.9,
            accel: 0.0,
        });
        let (h, _) = monitor_step(&cmd_hi, &MonitorMemory::default(), &limits, &cfg);
        assert!(h.recoverable);
        assert!(!h.fatal);

        // Frame stall watchdog
        let (_, mem1) = monitor_step(
            &nominal_inputs(1.0),
            &MonitorMemory::default(),
            &limits,
            &cfg,
        );
        let mut s1 = nominal_inputs(1.1);
        s1.frame_snapshot = -1;
        let (h1, mem2) = monitor_step(&s1, &mem1, &limits, &cfg);
        assert!(!h1.frame_stall);
        let mut s2 = nominal_inputs(1.2);
        s2.frame_snapshot = -1;
        let (h2, _) = monitor_step(&s2, &mem2, &limits, &cfg);
        assert!(h2.frame_stall);

        // M8 collision
        let mut col = nominal_inputs(0.0);
        col.collision = true;
        let (h_col, _) = monitor_step(&col, &MonitorMemory::default(), &limits, &cfg);
        assert!(h_col.collision);
        assert!(!h_col.is_ok());
    }

    #[test]
    fn m9_localization_integrity_and_aggregation() {
        let cfg = LocMonitorConfig::default();
        assert!(cfg.validate().is_ok());

        // Covariance bound trips M9:cov and after t_loc_lost trips M9:lost
        let mut mem = LocMonitorMemory::default();
        let mut last = None;
        for step in 0..=16u32 {
            let t = f64::from(step) * DT;
            let inp = LocMonitorInputs {
                t,
                updates: &[],
                var_s: 0.04,
                var_ey: 0.04, // sd = 0.20 > 0.10
                t_last_update: Some(t),
                kappa_map: Some(0.0),
                kappa_cam: Some(0.0),
                kappa_tol: 0.0,
            };
            let (lh, next) = loc_monitor_step(&inp, &mem, &cfg);
            mem = next;
            last = Some(lh);
        }
        let loc_health = last.expect("ran at least one M9 step");
        assert!(!loc_health.cov_ok);
        assert!(loc_health.degraded);
        assert!(loc_health.lost);
        assert!(loc_health.reasons.iter().any(|r| r == "M9:cov"));
        assert!(loc_health.reasons.iter().any(|r| r == "M9:lost"));

        // Aggregate with nominal M1-M8 health
        let (base, _) = monitor_step(
            &nominal_inputs(0.8),
            &MonitorMemory::default(),
            &VehicleLimits::default(),
            &MonitorConfig::default(),
        );
        let mut latches = FaultLatches::new();
        let agg = aggregate_health(&base, Some(&loc_health), &mut latches);
        assert!(agg.loc_lost);
        assert!(!agg.is_ok());
        assert_eq!(agg.severity(), Severity::Recoverable);
        assert!(latches.is_latched(MonitorId::M9Localization));

        latches.clear_all();
        assert_eq!(latches.mask(), 0);
        assert_eq!(latches.severity(), Severity::Ok);
    }

    #[test]
    fn chi2_ppf_matches_reference_values() {
        assert!((chi2_ppf(0.999, 1) - 10.827_566_171).abs() < 1e-9);
        assert!((chi2_ppf(0.999, 20) - 45.314_746_618).abs() < 1e-9);
        assert!((chi2_ppf(0.999, 40) - 73.401_957_519).abs() < 1e-9);
        // Wilson-Hilferty fallback for dof = 60 (~99.607)
        let q60 = chi2_ppf(0.999, 60);
        assert!((q60 - 99.607).abs() < 0.2);
    }
}
