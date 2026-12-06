"""M9: localization integrity monitor (MAP_LOCALIZATION_SLAM_DESIGN §3.3, §5, §9)."""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from adas.localization.acceptance import alarm_delay
from adas.safety.loc_monitor import (LocMonitorConfig, LocMonitorInputs, LocMonitorMemory,
                                     loc_monitor_init, loc_monitor_step)
from adas.sim.pipeline import stack_setup
from adas.sim.scenario import loc_catalogue

CFG = LocMonitorConfig()
SINGLE = LocMonitorConfig(nis_k=1, nis_n=1)
DT = 0.05


class Update:
    """Duck-typed stand-in for adas.localization.frenet_ekf.LocUpdate."""

    __slots__ = ("kind", "t_meas", "nis", "dof", "accepted", "lid")

    def __init__(self, nis: float, dof: int = 2, accepted: bool = True,
                 lid: int | None = None, t: float = 0.0) -> None:
        self.kind, self.t_meas, self.nis = "lane", t, nis
        self.dof, self.accepted, self.lid = dof, accepted, lid


def _inp(t: float = 0.0, **kw) -> LocMonitorInputs:
    base = dict(t=t, updates=(), var_s=0.01, var_ey=0.0025, t_last_update=t,
                kappa_map=0.0, kappa_cam=0.0)
    return LocMonitorInputs(**{**base, **kw})


def _run(inputs, mem=None, cfg=CFG):
    h, mem = loc_monitor_step(inputs, loc_monitor_init() if mem is None else mem, cfg)
    return h, mem


def _fill(nis: float, n: int = 8, lid: int | None = None, accepted: bool = True,
          t: float = 0.0) -> tuple:
    return tuple(Update(nis, accepted=accepted, lid=lid, t=t) for _ in range(n))


def test_nominal_is_ok():
    h, mem = _run(_inp(0.0, updates=_fill(1.0)))
    assert (h.degraded, h.lost, h.reasons) == (False, False, ())
    assert h.nis_ok and h.cov_ok and h.age_ok and h.kappa_ok and h.reject_ok
    assert h.nis_window == 8.0 and len(mem.nis_window) == 8


def test_nis_check_fires_and_clears():
    mem, t = loc_monitor_init(), 0.0
    for k in range(CFG.nis_k):                            # 8 x 5 = 40 > chi2_16(0.999) = 39.25
        t = k * DT
        h, mem = _run(_inp(t=t, updates=_fill(5.0)), mem)
        assert h.nis_ok is (k < CFG.nis_k - 1)            # persistence: no verdict before k ticks
    assert not h.nis_ok and h.degraded and h.reasons == ("M9:nis",)
    for k in range(20):                                   # one good update per tick pushes it out
        h, mem = _run(_inp(t=t + 0.05 * (k + 1), updates=(Update(1.0),)), mem)
        if h.nis_ok:
            break
    assert h.nis_ok and h.degraded is False


def test_nis_needs_n_min_samples():
    h, _ = _run(_inp(updates=_fill(1e6, n=CFG.n_min - 1)))
    assert h.nis_ok and not h.degraded            # no verdict below n_min
    nan_upd = tuple(Update(math.nan) for _ in range(CFG.n_min))
    h, mem = _run(_inp(updates=nan_upd))
    assert h.nis_ok and mem.nis_window == ()      # NaN samples are ignored entirely


def test_single_outlier_stays_in_window():
    # SINGLE keeps the verdict equal to the windowed fact; this test is about the window itself.
    mem = loc_monitor_init()
    h, mem = _run(_inp(updates=_fill(1.0, n=CFG.n_min) + (Update(1e6),)), mem, SINGLE)
    assert not h.nis_ok and len(mem.nis_window) == CFG.n_min + 1
    hits = 0
    for k in range(CFG.n_window):
        h, mem = _run(_inp(t=0.05 * k, updates=(Update(1.0),)), mem, SINGLE)
        hits += not h.nis_ok
    # the outlier keeps the statistic elevated until n_window newer samples exist
    assert hits == CFG.n_window - 1 and h.nis_ok and len(mem.nis_window) == CFG.n_window


def test_single_failing_tick_is_not_an_alarm_unless_nis_k_is_one():
    # one tick over the threshold, then nominal data: the verdict needs nis_k failing ticks
    bad = _fill(5.0)
    mem_single, mem = loc_monitor_init(), loc_monitor_init()
    h_single, mem_single = _run(_inp(t=0.0, updates=bad), mem_single, SINGLE)
    h, mem = _run(_inp(t=0.0, updates=bad), mem, CFG)
    assert not h_single.nis_ok and h.nis_ok
    for k in range(3 * CFG.nis_k):
        t = DT * (k + 1)
        h_single, mem_single = _run(_inp(t=t, updates=(Update(1.0),)), mem_single, SINGLE)
        h, mem = _run(_inp(t=t, updates=(Update(1.0),)), mem, CFG)
        assert h.nis_ok
    assert h_single.nis_ok and not h.degraded


def test_nis_trips_on_nis_k_consecutive_failing_ticks():
    mem = loc_monitor_init()
    first_bad = None
    for k in range(CFG.nis_k + 5):
        h, mem = _run(_inp(t=k * DT, updates=_fill(5.0)), mem)
        if not h.nis_ok:
            first_bad = k
            break
    assert first_bad == CFG.nis_k - 1                    # exact added latency (nis_k-1)*dt
    assert h.reasons == ("M9:nis",)


def test_added_detection_latency_is_within_budget():
    nis_k = CFG.nis_k
    assert (nis_k - 1) * DT <= 0.5                       # PROPOSED trip budget
    rng = np.random.default_rng(0)
    mem_fact, mem = loc_monitor_init(), loc_monitor_init()
    for k in range(200):                                 # warm, consistent filter
        upd = (Update(float(rng.chisquare(2))),)
        _, mem_fact = _run(_inp(t=k * DT, updates=upd), mem_fact, SINGLE)
        h, mem = _run(_inp(t=k * DT, updates=upd), mem, CFG)
        assert h.nis_ok
    t_fail, t_trip = None, None
    for k in range(40):                                  # NIS inflated x4 for 2 s
        t = (200 + k) * DT
        upd = (Update(4.0 * float(rng.chisquare(2))),)
        h_fact, mem_fact = _run(_inp(t=t, updates=upd), mem_fact, SINGLE)
        h, mem = _run(_inp(t=t, updates=upd), mem, CFG)
        if t_fail is None and not h_fact.nis_ok:
            t_fail = t
        if t_fail is not None and not h.nis_ok:
            t_trip = t
            break
    assert t_fail is not None and t_trip is not None     # 2 s of 4x NIS is caught
    assert t_trip - t_fail == pytest.approx((nis_k - 1) * DT)


def test_cov_check_fires_and_clears():
    h, _ = _run(_inp(var_ey=(CFG.sigma_ey_max * 1.1) ** 2))
    assert not h.cov_ok and h.reasons == ("M9:cov",) and h.degraded
    h, _ = _run(_inp(var_ey=CFG.sigma_ey_max ** 2))
    assert h.cov_ok and not h.degraded
    h, _ = _run(_inp(var_s=(CFG.sigma_s_max * 1.1) ** 2))
    assert not h.cov_ok and h.reasons == ("M9:cov",)
    h, _ = _run(_inp(var_s=math.nan))
    assert not h.cov_ok and h.degraded           # unknown covariance is not healthy


def test_age_check_fires_and_clears():
    h, _ = _run(_inp(t=5.0, t_last_update=None))
    assert not h.age_ok and h.reasons == ("M9:age",)   # frozen filter never looks healthy
    h, _ = _run(_inp(t=5.0, t_last_update=5.0 - CFG.t_update_max))
    assert h.age_ok and not h.degraded
    h, _ = _run(_inp(t=5.0, t_last_update=5.0 - CFG.t_update_max - DT))
    assert not h.age_ok


def test_age_trips_within_t_update_max_plus_one_tick():
    t_last = 10.0
    mem = loc_monitor_init()
    first_bad = None
    for k in range(1, 40):
        t = t_last + k * DT
        h, mem = _run(_inp(t=t, t_last_update=t_last), mem)
        if not h.age_ok:
            first_bad = t
            break
    assert first_bad is not None
    assert 0.0 <= first_bad - (t_last + CFG.t_update_max) <= DT + 1e-9


def test_kappa_check_is_k_of_n():
    mem, mism = loc_monitor_init(), dict(kappa_map=0.02, kappa_cam=0.0)
    for k in range(CFG.mismatch_n):                    # full window, all matching
        h, mem = _run(_inp(t=DT * k), mem)
        assert h.kappa_ok and not h.degraded
    for k in range(CFG.mismatch_k - 1):                # 4 of 8 mismatch
        h, mem = _run(_inp(t=1.0 + DT * k, **mism), mem)
        assert h.kappa_ok and not h.degraded
    h, mem = _run(_inp(t=1.5, **mism), mem)
    assert not h.kappa_ok and h.reasons == ("M9:kappa",)   # 5 of 8
    for k in range(4):                                 # mismatches age out, not one sample later
        h, mem = _run(_inp(t=1.55 + DT * k), mem)
        assert h.kappa_ok is (k == 3)
    assert h.kappa_ok and not h.degraded


def test_kappa_bound_is_not_a_mismatch():
    mem = loc_monitor_init()
    for k in range(CFG.mismatch_n):
        h, mem = _run(_inp(t=DT * k), mem)
    for k in range(CFG.mismatch_k - 1):                # 4 of 8 mismatch
        h, mem = _run(_inp(t=1.0 + DT * k, kappa_map=0.02), mem)
    h, mem = _run(_inp(t=1.5, kappa_map=CFG.kappa_mismatch), mem)
    assert h.kappa_ok and len(mem.kappa_window) == CFG.mismatch_n and not h.degraded


def test_kappa_needs_both_inputs():
    h, mem = _run(_inp(kappa_map=None, kappa_cam=0.5))
    assert h.kappa_ok and mem.kappa_window == ()
    h, _ = _run(_inp(kappa_map=0.5, kappa_cam=math.nan), mem)
    assert h.kappa_ok and mem.kappa_window == ()


def test_reject_check_fires_and_clears():
    mem = loc_monitor_init()
    rejected = _fill(1.0, n=5, lid=1, accepted=False) + _fill(1.0, n=3, lid=2)
    h, mem = _run(_inp(updates=rejected), mem)
    assert not h.reject_ok and h.reasons == ("M9:reject",)   # 5/8 > 0.5
    for k in range(CFG.n_window):
        h, mem = _run(_inp(t=DT * k, updates=(Update(1.0, lid=3),)), mem)
    assert h.reject_ok and not h.degraded
    assert mem.landmark_window.count(False) == 0


def test_reject_ignores_non_landmark_updates_and_n_min():
    updates = tuple(Update(1.0, accepted=False) for _ in range(CFG.n_min - 1))
    h, mem = _run(_inp(updates=updates))
    assert h.reject_ok and mem.landmark_window == ()   # no lid -> no landmark sample
    rejected = _fill(1.0, n=CFG.n_min - 1, lid=1, accepted=False)
    h, _ = _run(_inp(updates=rejected))
    assert h.reject_ok                                 # below n_min: no verdict


def test_lost_after_t_loc_lost_of_continuous_degradation():
    mem = loc_monitor_init()
    for k in range(20):                                     # healthy until t = 0.95
        h, mem = _run(_inp(t=k * DT), mem)
        assert not h.degraded and not h.lost
    first_lost = None
    for k in range(100):                                    # degraded from t = 1.0
        t = 1.0 + k * DT
        h, mem = _run(_inp(t=t, t_last_update=None), mem)
        if h.lost:
            first_lost = t
            break
    assert first_lost is not None
    assert abs(first_lost - (1.0 + CFG.t_loc_lost)) <= DT + 1e-9
    assert h.reasons == ("M9:age", "M9:lost")


def test_lost_timer_restarts_after_recovery():
    mem = loc_monitor_init()
    for k in range(41):                                     # degraded t = 0 .. 2.0 -> lost
        h, mem = _run(_inp(t=k * DT, t_last_update=None), mem)
    assert h.lost
    h, mem = _run(_inp(t=2.05), mem)
    assert (h.lost, h.degraded, mem.t_deg_start) == (False, False, None)
    h, mem = _run(_inp(t=2.10, t_last_update=None), mem)
    assert h.degraded and not h.lost and mem.t_deg_start == 2.10
    first_lost = None
    for k in range(1, 60):
        t = 2.10 + k * DT
        h, mem = _run(_inp(t=t, t_last_update=None), mem)
        if h.lost:
            first_lost = t
            break
    assert first_lost is not None                          # full t_loc_lost elapses again
    assert abs(first_lost - (2.10 + CFG.t_loc_lost)) <= DT + 1e-9


def test_empty_updates_change_nothing_but_keep_state():
    mem = LocMonitorMemory(nis_window=((1.0, 2),), landmark_window=(True,), kappa_window=(False,))
    h, out = _run(_inp(updates=(), kappa_map=None, kappa_cam=None), mem)
    assert not h.degraded and h.nis_window == 1.0
    assert out.nis_window == mem.nis_window and out.landmark_window == mem.landmark_window
    assert out.kappa_window == mem.kappa_window
    h, _ = _run(_inp(t=1.0, updates=(), t_last_update=None))
    assert h.reasons == ("M9:age",)                        # empty updates are not an age failure


def test_inputs_and_memory_are_not_mutated():
    updates = (Update(2.0, lid=1), Update(3.0, lid=None, accepted=False))
    inp = _inp(t=1.0, updates=updates, kappa_map=0.02)
    before = tuple((u.nis, u.dof, u.accepted, u.lid) for u in updates)
    mem = loc_monitor_init()
    h, out = loc_monitor_step(inp, mem)
    assert out is not mem and mem == loc_monitor_init()
    assert inp.updates == updates
    assert tuple((u.nis, u.dof, u.accepted, u.lid) for u in inp.updates) == before
    assert inp.t == 1.0 and inp.kappa_map == 0.02 and len(out.nis_window) == 1


def _alarm_runs(cfg: LocMonitorConfig, n_seeds: int = 30, n_ticks: int = 1200
                ) -> tuple[list[int], int]:
    per_run, runs_lost = [], 0
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        mem, alarms, lost = loc_monitor_init(), 0, False
        for k in range(n_ticks):
            t = k * DT
            upd = (Update(float(rng.chisquare(2)), t=t),)
            h, mem = loc_monitor_step(_inp(t=t, updates=upd), mem, cfg)
            alarms += int(not h.nis_ok)
            lost = lost or h.lost
        per_run.append(alarms)
        runs_lost += int(lost)
    return per_run, runs_lost


def test_nis_window_does_not_false_alarm_on_nominal_data():
    per_run, runs_lost = _alarm_runs(CFG)                # 30 runs x 60 s at 20 Hz
    mean = float(np.mean(per_run))
    msg = f"mean NIS alarm ticks/run = {mean:.3f} (max {max(per_run)}), lost runs = {runs_lost}/30"
    assert runs_lost == 0, msg
    assert mean <= 1.0, msg


def test_single_tick_config_still_false_alarms():
    # nis_k = nis_n = 1 keeps the old behaviour: the marginal 0.001 tail fires on a single tick
    per_run, _ = _alarm_runs(SINGLE)
    mean = float(np.mean(per_run))
    assert mean > 0.5, f"single-tick config no longer false-alarms: mean {mean:.3f}/run"


def test_config_rejects_invalid_nis_k():
    with pytest.raises(ValueError):
        LocMonitorConfig(nis_k=0)
    with pytest.raises(ValueError):
        LocMonitorConfig(nis_k=3, nis_n=2)



def _biased(nu_beta: float, n: int, t: float) -> tuple:
    return tuple(SimpleNamespace(kind="landmark", t_meas=t, nis=1.0, dof=2, accepted=True, lid=i,
                                 nu=(0.0, nu_beta), rho=20.0) for i in range(n))


def test_constant_sign_landmark_residual_degrades_and_alternating_does_not():
    """A map offset too small for NIS still has one sign: 20 residuals of 1.5 sigma give |z| 6.7."""
    for sign, expect in ((1.0, True), (-1.0, False)):
        mem, h = None, None
        for k in range(10):
            h, mem = _run(_inp(k * DT, updates=_biased(1.5 * sign ** k, 2, k * DT)), mem)
        assert ("M9:bias" in h.reasons) is expect
    h, _ = _run(_inp(5.0), mem)                  # residuals leave the window after 1 s
    assert h.bias_ok


def test_kappa_tolerance_widens_the_mismatch_bound():
    for tol, expect in ((0.0, False), (0.002, True)):
        mem, h = None, None
        for k in range(8):
            h, mem = _run(_inp(k * DT, kappa_map=0.003, kappa_cam=0.0, kappa_tol=tol), mem)
        assert h.kappa_ok is expect


def test_map_dl_moves_only_the_mapped_landmarks_beyond_the_onset():
    sc = loc_catalogue()[0]
    bad = replace(sc, faults=replace(sc.faults, map_dl=0.3, map_s_from=50.0))
    ref, marks = (stack_setup(x, x.road()).marks for x in (sc, bad))
    assert all(m.l - r.l == pytest.approx(0.3 if r.s >= 50.0 else 0.0)
               for r, m in zip(ref, marks, strict=True))


def test_acceptance_alarm_delay_counts_only_an_alarm_active_after_the_onset():
    t = np.arange(6) * 0.1
    after = t >= 0.25
    flag = lambda *i: np.isin(np.arange(6), i)                                  # noqa: E731
    assert alarm_delay(flag(4), after, t) == pytest.approx(0.1)
    assert alarm_delay(flag(1, 2, 3, 4), after, t) == 0.0        # early and still active
    assert alarm_delay(flag(0, 1), after, t) == math.inf         # cleared before the onset
    assert alarm_delay(flag(5), np.zeros(6, bool), t) == 0.0     # stopped before the onset


def _rho_updates(nu_rho: np.ndarray, t: float) -> tuple:
    return tuple(SimpleNamespace(kind="landmark", t_meas=t, nis=1.0, dof=2, accepted=True, lid=i,
                                 nu=(float(x), 0.0), rho=40.0) for i, x in enumerate(nu_rho))


def _trip_tick(drift: float, ticks: int, seed: int = 0) -> int | None:
    """First tick with M9:bias for unit-variance range residuals of mean `drift` (3 per tick)."""
    rng, mem = np.random.default_rng(seed), None
    for k in range(ticks):
        h, mem = _run(_inp(k * DT, updates=_rho_updates(rng.normal(drift, 1.0, 3), k * DT)), mem)
        if "M9:bias" in h.reasons:
            return k
    return None


def test_small_constant_range_bias_trips_bias_cusum_and_holds():
    """0.5 sigma of range bias on 3 landmarks per tick: invisible to the 1 s signed sum's
    margin, but a CUSUM sums it up."""
    ks = [_trip_tick(-0.5, 60, seed) for seed in range(8)]    # one seed is a noisy sample
    assert None not in ks and sorted(ks)[len(ks) // 2] <= 40


def test_cusum_is_silent_on_nominal_residuals_and_both_signs_count():
    assert all(_trip_tick(0.0, 1200, seed) is None for seed in range(20))   # 20 x 60 s
    assert _trip_tick(+0.5, 60) is not None


def test_cusum_alarm_is_held_until_the_statistic_has_decayed():
    rng, mem, flags = np.random.default_rng(1), None, []
    for k in range(160):
        drift = -0.5 if k < 45 else 0.0
        h, mem = _run(_inp(k * DT, updates=_rho_updates(rng.normal(drift, 1.0, 3), k * DT)), mem)
        flags.append(h.bias_ok)
    first = flags.index(False)
    assert not any(flags[first:first + 5]) and flags[-1]      # latched, then released


STEP_SIGMA = 1.4     # [sigma] mean range residual left in the first 0.3 s after a +0.5 m step (replay, 60 runs)


def _step_run(seed: int, step: float, t_on: float = 10.0, ticks: int = 400) -> float:
    """[s] from the onset to the first M9:bias; inf if none. 3 landmarks per tick."""
    rng, mem = np.random.default_rng(seed), None
    for k in range(ticks):
        t = k * DT
        nu = rng.normal(step if t >= t_on - 1e-9 else 0.0, 1.0, 3)
        h, mem = _run(_inp(t, updates=_rho_updates(nu, t)), mem)
        if "M9:bias" in h.reasons and t >= t_on - 1e-9:
            return t - t_on
    return math.inf


def test_range_step_trips_bias_within_0_3_s():
    delays = [_step_run(seed, STEP_SIGMA) for seed in range(30)]
    assert max(delays) <= 0.3 + 1e-9, f"delays {sorted(delays)[-5:]}"


def test_range_step_detector_is_silent_on_90_nominal_runs():
    assert all(_step_run(seed, 0.0, ticks=1200) == math.inf for seed in range(90))
