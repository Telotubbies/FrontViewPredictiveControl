"""L: bumpless lateral hand-over (ENGAGED MPC <-> DEGRADED pure-pursuit fallback) [SIM-SURROGATE].

Reproduces the a_y spike in the closed loop on the catalogue's clothoid R100 arc at 60 km/h.
DEGRADED is held by repeated SHORT MPC solver faults (each below n_fail_max, so the supervisor
stays in DEGRADED instead of escalating to MRM). v_deg is raised to 60 km/h here: the production
40 km/h DEGRADED cap masks the fallback's understeer, and this is the speed at which the evidence
was measured.

Measured [SIM-SURROGATE], seed 0, before -> after the pure-pursuit feed-forward fix:
  peak |a_y| around the source switches   4.32 -> 2.55 m/s^2  (bound 3.0)
  peak |e_y| in the run                   0.65 -> 0.08 m      (bound 0.35)
  pure pursuit alone, R100 at 60 km/h     0.66 -> 0.03 m      (steady |e_y| bound 0.10)
The cause was the fallback: its steady-state curvature feed-forward used the plain wheelbase and
ignored the rear-axle slip drift, so it settled ~0.66 m outside on R100. The MPC re-entry itself
was already warm (u_prev = applied PP command, plan retained) and the arbiter already limits
|d delta| <= delta_rate_max dt.
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from adas.control.common import LateralInput
from adas.control.geometric import PurePursuitConfig, pure_pursuit_lane
from adas.core.types import LateralCmd, VehicleParams
from adas.road import tracks
from adas.road.path import Path
from adas.sim.lateral_harness import initial_state_on_path, run_lateral
from adas.sim.runner import RunConfig, RunLog, run_scenario
from adas.sim.scenario import CLOTHOID_LEN, Criteria, Faults, KMH, Scenario

P = VehicleParams()
PP = PurePursuitConfig()
CFG = replace(RunConfig(), v_deg=60.0 * KMH)   # stress the hand-over at the measured speed
A_Y_BOUND = 3.0                                 # [m/s^2] comfort bound
E_Y_BOUND = 0.35                                # [m] bounded offset through the hand-over
PP_E_Y_BOUND = 0.10                             # [m] steady |e_y| for PP alone on R100
SWITCH_WINDOW = 2.0                             # [s] after a source switch


def _r100_clothoid() -> Path:
    k, lt = 1.0 / 100.0, CLOTHOID_LEN
    return tracks.from_pieces([(40.0, 0, 0), (lt, 0, k), (110.0, k, k), (lt, k, 0),
                               (300.0, 0, 0)])


def _degraded_curve_scenario() -> Scenario:
    # six 2-tick faults, 0.5 s apart: n_fail never reaches n_fail_max, so DEGRADED persists
    # while the recovery hysteresis (t_hyst) is continuously reset.
    faults = Faults(solver_fail=tuple((6.0 + 0.5 * j, 6.08 + 0.5 * j) for j in range(6)))
    return Scenario("HANDOVER-degraded-curve-R100-60", _r100_clothoid, 60.0 * KMH, 60.0 * KMH,
                    25.0, faults=faults,
                    criteria=Criteria(must_visit=("DEGRADED",), final_states=("ENGAGED",)))


@lru_cache(maxsize=None)
def _handover_log(seed: int) -> RunLog:
    return run_scenario(_degraded_curve_scenario(), seed, CFG)


def _src_switches(src: np.ndarray) -> list[int]:
    return [i for i in range(1, len(src)) if src[i] != src[i - 1]]


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_degraded_curve_handover_keeps_a_y_and_e_y_bounded(seed: int) -> None:
    log = _handover_log(seed)
    st = np.asarray(log.col("state")).astype(str)
    src = np.asarray(log.col("lat_src")).astype(str)
    a_y = np.asarray(log.col("a_y"))
    e_y = np.asarray(log.col("e_y"))
    switches = _src_switches(src)
    assert "DEGRADED" in st and st[-1] == "ENGAGED"
    pairs = [(src[i - 1], src[i]) for i in switches]
    assert ("MPC", "PP") in pairs and ("PP", "MPC") in pairs, "hand-over not exercised"
    window = int(round(SWITCH_WINDOW / log.dt))
    peak = max(float(np.max(np.abs(a_y[i:i + window]))) for i in switches)
    assert peak <= A_Y_BOUND, f"seed {seed}: peak |a_y| {peak:.2f} > {A_Y_BOUND}"
    e_y_max = float(np.max(np.abs(e_y)))
    assert e_y_max <= E_Y_BOUND, f"seed {seed}: |e_y| {e_y_max:.2f} > {E_Y_BOUND} m"


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_source_switch_never_exceeds_delta_rate(seed: int) -> None:
    log = _handover_log(seed)
    src = np.asarray(log.col("lat_src")).astype(str)
    delta = np.asarray(log.col("delta_cmd"))
    step = P.delta_rate_max * log.dt
    for i in _src_switches(src):
        assert math.isfinite(delta[i]) and math.isfinite(delta[i - 1])
        assert abs(delta[i] - delta[i - 1]) <= step + 1e-9, (
            f"seed {seed}: {src[i - 1]} -> {src[i]} at t={i * log.dt:.2f} jumped "
            f"{abs(delta[i] - delta[i - 1]):.4f} > {step:.4f} rad")


def _pp_controller(inp: LateralInput) -> LateralCmd:
    return pure_pursuit_lane(inp.rear.e_y, inp.rear.e_psi, inp.rear.kappa, inp.v, P, PP)


def test_pp_alone_holds_r100_at_60_kmh() -> None:
    path = tracks.arc(100.0, math.pi / 2, "right", lead_in=30.0, lead_out=30.0)
    s0 = initial_state_on_path(path, P, 1.0, 0.0, 60.0 * KMH)
    tr = run_lateral(_pp_controller, path, P, s0, v_ref=60.0 * KMH, t_end=30.0)
    on_arc = (tr.s > 80.0) & (tr.s < 160.0)
    assert np.count_nonzero(on_arc) > 50, "trace did not reach the constant-curvature arc"
    steady = float(np.max(np.abs(tr.e_y[on_arc])))
    assert steady <= PP_E_Y_BOUND, f"PP steady |e_y| {steady:.3f} > {PP_E_Y_BOUND} m on R100"
