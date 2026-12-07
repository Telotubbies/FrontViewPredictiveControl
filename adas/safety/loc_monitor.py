"""Monitor M9: localization integrity [SIM-SURROGATE].

Turns the localization EKF's facts into a health verdict for the supervisor guards
(MAP_LOCALIZATION_SLAM_DESIGN §3.3, §5 and §9): a windowed NIS test, a covariance bound, an
update-age check (a frozen filter with small P must not look healthy), a k-of-n map/camera
curvature mismatch test and a k-of-n landmark rejection ratio. Every check returns a fact and
the caller decides; no check fires on a single sample.

Inputs are duck-typed: `updates` holds records with `.kind`, `.t_meas`, `.nis`, `.dof`,
`.accepted` and `.lid` (the concurrent `adas.localization.frenet_ekf.LocUpdate`), so this module
imports no localization code. Thresholds are design choices, not measured. [SIM-SURROGATE]

Window behaviour: the NIS window keeps the last `n_window` accepted, finite samples, so the per-tick
false-alarm probability is 1 - p_alarm whatever the window length (the marginal tail probability of
the sum). One outlier stays in the sum until `n_window` newer accepted updates exist, i.e. for at
most `n_window` - 1 further updates; while it is inside, it dominates the sum, so a single spike can
trip the fact and keeps the statistic elevated for about 1 s at 20 Hz. It cannot alarm before `n_min`
samples exist, and averaging hides nothing once the window is full: after the spike leaves it is
simply gone.

Persistence: the windowed test is a fact; the verdict is k-of-n over ticks. `nis_ok` is False only
when the windowed test fails on at least `nis_k` of the last `nis_n` ticks, so a single tick of
evidence is never a verdict. In the closed loop the rolling sum hovers just over the threshold for up
to 10 ticks (a lane outlier is echoed by the 3-4 landmark updates per tick), hence `nis_k = 11`: the
nominal scenarios then raise no NIS alarm. The cost is added detection latency: under a sustained
fault the windowed test fails on every tick, so the verdict trips on the k-th consecutive failure,
i.e. (nis_k - 1) * dt later, which spends the whole 0.5 s budget at dt = 0.05 s. `nis_k = nis_n = 1`
recovers the old single-tick behaviour, which the synthetic test shows still false-alarms.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import chi2


@dataclass(frozen=True, slots=True)
class LocMonitorConfig:
    n_window: int = 20               # accepted updates / landmark updates / k-N ticks
    p_alarm: float = 0.999
    n_min: int = 8                   # no NIS or reject verdict below this many samples
    nis_k: int = 11                  # windowed NIS must fail on this many of the last ...
    nis_n: int = 11                  # ... nis_n ticks; worst added latency (nis_k-1)*dt
    sigma_ey_max: float = 0.10       # [m]
    sigma_s_max: float = 1.0         # [m]
    t_update_max: float = 0.3        # [s] age of the last accepted update
    # [1/m] map vs camera curvature. 0.0015 is 7 sigma of the SURROGATE camera (2e-4); a real
    # camera is far noisier and needs its own measured value (see perception/lane_cam.py).
    kappa_mismatch: float = 0.0015
    mismatch_k: int = 5
    mismatch_n: int = 8
    reject_ratio_max: float = 0.5    # over the last n_window landmark updates
    t_loc_lost: float = 0.7          # [s] degraded held continuously (0.3 s detect + 0.7 s = 1 s)
    # signed landmark residual: a 0.3 m map offset never trips NIS, but its innovations share a
    # sign. Nominal 90-run maximum |z| was 4.1 (30 seeds x 3 roads), so 5.0 leaves a margin.
    bias_window_s: float = 1.0
    bias_z_max: float = 5.0
    bias_k: int = 2                  # consecutive ticks
    # PROPOSED CUSUM on the signed range residual (unit variance when healthy). The EKF absorbs a
    # station offset, so the residual that is left is ~0.5 sigma and the 1 s sum cannot tell it
    # from noise. Nominal maximum of the statistic over 180 runs: 19.0 at k = 0.25, h = 24.
    cusum_k: float = 0.25            # [sigma] allowance per landmark update
    cusum_h: float = 24.0            # alarm above; released once below cusum_release * cusum_h
    cusum_release: float = 0.5
    # Short-window z on the signed range residual, for a step. After a +0.5 m station step the EKF
    # leaves ~1.4 sigma for the first 0.3 s (matched-filter SNR 9.6 there). 0.3 s window, z > 4.5:
    # nominal maximum 3.73 (seeds 0-29) / 3.80 (seeds 30-59), 18 % margin. 0 disables it.
    bias_short_s: float = 0.3
    bias_short_z: float = 4.5

    def __post_init__(self) -> None:
        if not 1 <= self.nis_k <= self.nis_n:
            raise ValueError(f"need 1 <= nis_k <= nis_n, got {self.nis_k}, {self.nis_n}")


@dataclass(frozen=True, slots=True)
class LocMonitorInputs:
    t: float
    updates: tuple
    var_s: float
    var_ey: float
    t_last_update: float | None
    kappa_map: float | None
    kappa_cam: float | None
    kappa_tol: float = 0.0               # map curvature spread within the station uncertainty


@dataclass(frozen=True, slots=True)
class LocHealth:
    degraded: bool
    lost: bool
    nis_ok: bool
    cov_ok: bool
    age_ok: bool
    kappa_ok: bool
    reject_ok: bool
    nis_window: float
    reasons: tuple[str, ...]
    bias_ok: bool = True


@dataclass(frozen=True, slots=True)
class LocMonitorMemory:
    nis_window: tuple[tuple[float, int], ...] = ()
    landmark_window: tuple[bool, ...] = ()
    kappa_window: tuple[bool, ...] = ()
    t_deg_start: float | None = None
    nis_flags: tuple[bool, ...] = ()      # per-tick windowed-NIS results, oldest first
    residuals: tuple[tuple[float, float, float, float], ...] = ()   # (t, nu_rho, nu_beta, 1/rho)
    bias_run: int = 0                     # consecutive ticks with |z| above the bound
    cusum: tuple[float, float, bool] = (0.0, 0.0, False)   # (S+, S-, alarm latched)


def loc_monitor_init() -> LocMonitorMemory:
    return LocMonitorMemory()


def _sd(var: float) -> float:
    return math.sqrt(var) if math.isfinite(var) and var >= 0.0 else math.inf


def _keep_last(items: list, n: int) -> list:
    del items[:max(len(items) - n, 0)]
    return items


def _nis_check(window: tuple[tuple[float, int], ...], cfg: LocMonitorConfig) -> tuple[bool, float]:
    total = math.fsum(n for n, _ in window)
    dof = sum(d for _, d in window)
    ok = len(window) < cfg.n_min or dof <= 0 or total <= chi2.ppf(cfg.p_alarm, dof)
    return ok, total


def _nis_verdict(flags: tuple[bool, ...], cfg: LocMonitorConfig) -> tuple[bool, tuple[bool, ...]]:
    flags = tuple(_keep_last(list(flags), cfg.nis_n))
    return flags.count(False) < cfg.nis_k, flags


def _reject_check(window: tuple[bool, ...], cfg: LocMonitorConfig) -> bool:
    return len(window) < cfg.n_min or window.count(False) <= cfg.reject_ratio_max * len(window)


def _kappa_check(window: tuple[bool, ...], cfg: LocMonitorConfig) -> bool:
    return len(window) < cfg.mismatch_n or sum(window) < cfg.mismatch_k


def _bias_z(res: tuple[tuple[float, float, float, float], ...], n_min: int) -> float:
    """Largest |z| of the two signed sums. Bearing is weighted by 1/rho: a lateral offset dl
    turns the bearing by dl/rho, so near landmarks carry the information."""
    if len(res) < n_min:
        return 0.0
    w2 = math.fsum(r[3] ** 2 for r in res)
    return max(abs(math.fsum(r[1] for r in res)) / math.sqrt(len(res)),
               abs(math.fsum(r[2] * r[3] for r in res)) / math.sqrt(w2))


def _short_bias(res: tuple, t: float, cfg: LocMonitorConfig) -> bool:
    near = [r[1] for r in res if r[0] >= t - cfg.bias_short_s - 1e-9]
    return (cfg.bias_short_s > 0.0 and len(near) >= 4
            and abs(math.fsum(near)) / math.sqrt(len(near)) > cfg.bias_short_z)


def _cusum(inp: LocMonitorInputs, mem: LocMonitorMemory,
           cfg: LocMonitorConfig) -> tuple[float, float, bool]:
    up, dn, on = mem.cusum
    for u in inp.updates:
        nu = getattr(u, "nu", None)
        if u.accepted and nu is not None and math.isfinite(nu[0]):
            up, dn = max(0.0, up + nu[0] - cfg.cusum_k), max(0.0, dn - nu[0] - cfg.cusum_k)
    top = max(up, dn)
    return up, dn, top > (cfg.cusum_h * cfg.cusum_release if on else cfg.cusum_h)


def _residuals(inp: LocMonitorInputs, mem: LocMonitorMemory, cfg: LocMonitorConfig) -> tuple:
    new = tuple((inp.t, *u.nu, 1.0 / u.rho) for u in inp.updates
                if u.accepted and getattr(u, "nu", None) is not None)
    return tuple(r for r in mem.residuals + new if r[0] > inp.t - cfg.bias_window_s)


def _absorb(inp: LocMonitorInputs, mem: LocMonitorMemory,
            cfg: LocMonitorConfig) -> tuple[list, list, list]:
    nis, landmarks, kappa = list(mem.nis_window), list(mem.landmark_window), list(mem.kappa_window)
    for u in inp.updates:
        if u.accepted and not math.isnan(u.nis):
            nis.append((float(u.nis), int(u.dof)))
        if u.lid is not None:
            landmarks.append(bool(u.accepted))
    paired = inp.kappa_map is not None and inp.kappa_cam is not None
    if paired and math.isfinite(inp.kappa_map) and math.isfinite(inp.kappa_cam):
        kappa.append(abs(inp.kappa_map - inp.kappa_cam) > cfg.kappa_mismatch + inp.kappa_tol)
    return (_keep_last(nis, cfg.n_window), _keep_last(landmarks, cfg.n_window),
            _keep_last(kappa, cfg.mismatch_n))


def loc_monitor_step(inp: LocMonitorInputs, mem: LocMonitorMemory,
                     cfg: LocMonitorConfig = LocMonitorConfig()
                     ) -> tuple[LocHealth, LocMonitorMemory]:
    nis, landmarks, kappa = _absorb(inp, mem, cfg)
    nis_test_ok, nis_total = _nis_check(tuple(nis), cfg)
    nis_ok, nis_flags = _nis_verdict(mem.nis_flags + (nis_test_ok,), cfg)
    cov_ok = _sd(inp.var_ey) <= cfg.sigma_ey_max and _sd(inp.var_s) <= cfg.sigma_s_max
    age_ok = inp.t_last_update is not None and inp.t - inp.t_last_update <= cfg.t_update_max
    kappa_ok = _kappa_check(tuple(kappa), cfg)
    reject_ok = _reject_check(tuple(landmarks), cfg)
    res = _residuals(inp, mem, cfg)
    bias_run = mem.bias_run + 1 if _bias_z(res, cfg.n_min) > cfg.bias_z_max else 0
    cusum = _cusum(inp, mem, cfg)
    bias_ok = bias_run < cfg.bias_k and not cusum[2] and not _short_bias(res, inp.t, cfg)
    degraded = not (nis_ok and cov_ok and age_ok and kappa_ok and reject_ok and bias_ok)
    if not degraded:
        t_deg_start = None
    elif mem.t_deg_start is None:
        t_deg_start = inp.t
    else:
        t_deg_start = mem.t_deg_start
    lost = degraded and inp.t - t_deg_start >= cfg.t_loc_lost
    flags = ((nis_ok, "M9:nis"), (cov_ok, "M9:cov"), (age_ok, "M9:age"),
             (kappa_ok, "M9:kappa"), (reject_ok, "M9:reject"), (bias_ok, "M9:bias"))
    reasons = tuple(name for ok, name in flags if not ok) + (("M9:lost",) if lost else ())
    health = LocHealth(degraded, lost, nis_ok, cov_ok, age_ok, kappa_ok, reject_ok,
                       nis_total, reasons, bias_ok)
    return health, LocMonitorMemory(tuple(nis), tuple(landmarks), tuple(kappa), t_deg_start,
                                   nis_flags, res, bias_run, cusum)
