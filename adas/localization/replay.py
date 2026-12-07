"""Offline localization fixtures, replay and scoring (MAP_LOCALIZATION_SLAM_DESIGN §9).

[SIM-SURROGATE] The fixtures are recorded from the closed-loop surrogate and the
acceptance numbers around them are PROPOSED, not measured on a vehicle.

A SensorStream is the recorded sensor view of one run: odometry (including the rear-axle
lateral body speed, when the log carries it), lane-camera measurements (NaN while the camera
had no lane), landmark range-bearing detections, and the privileged truth columns.  replay()
reads only the sensor columns, so the estimator never sees truth; score() reads the truth
columns and nothing else.

The stream persists as a .npz of plain numeric arrays (allow_pickle=False) plus a
JSON meta string; the ragged landmark list is stored as a flat (rho, beta) array
with one count per tick.

Older logs/fixtures have no v_y_rear column: their stream carries None and replay runs with
v_y_rear = 0 (the kinematic assumption).  A run that fed a non-zero v_y_rear online is
reproduced only from a log that recorded it.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats

from adas.localization.frenet_ekf import (Landmark, LandmarkObs, LaneObs, LocConfig,
                                          LocInputs, MapLike, loc_init, loc_step)

_REQUIRED_COLS = ("t", "v_m", "r_m", "lane_ey_m", "lane_epsi_m", "lm_obs",
                  "s", "e_y", "e_psi")
_ALPHA = 0.05          # two-sided coverage of the NEES consistency band


@dataclass(frozen=True, slots=True)
class SensorStream:
    """One recorded tick stream; truth columns are for score() only."""

    t: np.ndarray
    v_m: np.ndarray
    r_m: np.ndarray
    lane_ey: np.ndarray                    # NaN when the lane camera had no lane
    lane_epsi: np.ndarray                  # NaN when the lane camera had no lane
    lm_obs: tuple[tuple[tuple[float, float], ...], ...]     # per tick: ((rho, beta), ...)
    s_true: np.ndarray
    e_y_true: np.ndarray
    e_psi_true: np.ndarray
    meta: dict
    v_y_rear: np.ndarray | None = None     # rear-axle lateral body speed; None = not recorded


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """Per-tick offline estimate plus the landmark update bookkeeping."""

    est_s: np.ndarray
    est_ey: np.ndarray
    var_s: np.ndarray
    nis_lm: tuple[float, ...]              # NIS of ACCEPTED landmark updates only
    n_rejected: int
    n_accepted: int
    est_epsi: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class LocScore:
    """Ground-truth error and filter-consistency statistics of one replay."""

    ate_s_rms: float
    ate_s_max: float
    ate_ey_rms: float
    nees_s_mean: float
    nis_lm_mean: float
    consistency_ok: bool
    n: int


def stream_from_log(log) -> SensorStream:
    """Build a stream from a RunLog with the loc_mode="est" columns."""
    missing = [name for name in _REQUIRED_COLS if name not in log.rows]
    if missing:
        raise ValueError(f"stream_from_log: missing column {missing[0]!r}")
    if len(log.rows["t"]) == 0:
        raise ValueError("stream_from_log: log is empty (column 't' has no rows)")
    return SensorStream(
        t=np.asarray(log.rows["t"], dtype=float),
        v_m=np.asarray(log.rows["v_m"], dtype=float),
        r_m=np.asarray(log.rows["r_m"], dtype=float),
        lane_ey=np.asarray(log.rows["lane_ey_m"], dtype=float),
        lane_epsi=np.asarray(log.rows["lane_epsi_m"], dtype=float),
        lm_obs=tuple(tuple((float(rho), float(beta)) for rho, beta in obs)
                     for obs in log.rows["lm_obs"]),
        s_true=np.asarray(log.rows["s"], dtype=float),
        e_y_true=np.asarray(log.rows["e_y"], dtype=float),
        e_psi_true=np.asarray(log.rows["e_psi"], dtype=float),
        meta={"scenario": log.scenario, "seed": int(log.seed), "dt": float(log.dt)},
        v_y_rear=(np.asarray(log.rows["v_y_rear"], dtype=float)
                  if "v_y_rear" in log.rows else None),
    )


def save_stream(stream: SensorStream, path: str | os.PathLike) -> None:
    """Write the stream as .npz (numeric arrays + JSON meta, no pickle)."""
    flat = np.array([x for obs in stream.lm_obs for pair in obs for x in pair], dtype=float)
    counts = np.array([len(obs) for obs in stream.lm_obs], dtype=np.int64)
    arrays = dict(
        t=stream.t, v_m=stream.v_m, r_m=stream.r_m,
        lane_ey=stream.lane_ey, lane_epsi=stream.lane_epsi,
        s_true=stream.s_true, e_y_true=stream.e_y_true, e_psi_true=stream.e_psi_true,
        lm_flat=flat, lm_counts=counts,
        meta=np.array(json.dumps(stream.meta, sort_keys=True)),
    )
    if stream.v_y_rear is not None:
        arrays["v_y_rear"] = stream.v_y_rear
    np.savez(os.fspath(path), **arrays)


def _unpack_lm(flat: np.ndarray, counts: list[int]) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Split the flat (rho, beta) array back into one tuple per tick."""
    if int(np.sum(counts)) != len(flat):
        raise ValueError("load_stream: lm_counts do not match lm_flat")
    ticks, i = [], 0
    for n in counts:
        ticks.append(tuple((float(r), float(b)) for r, b in flat[i:i + n]))
        i += n
    return tuple(ticks)


def load_stream(path: str | os.PathLike) -> SensorStream:
    """Read a stream written by save_stream(); arrays are returned bit-exact."""
    with np.load(os.path.abspath(os.fspath(path)), allow_pickle=False) as d:
        flat = np.asarray(d["lm_flat"], dtype=float).reshape(-1, 2)
        counts = [int(c) for c in np.asarray(d["lm_counts"]).tolist()]
        return SensorStream(
            t=np.asarray(d["t"], dtype=float),
            v_m=np.asarray(d["v_m"], dtype=float),
            r_m=np.asarray(d["r_m"], dtype=float),
            lane_ey=np.asarray(d["lane_ey"], dtype=float),
            lane_epsi=np.asarray(d["lane_epsi"], dtype=float),
            lm_obs=_unpack_lm(flat, counts),
            s_true=np.asarray(d["s_true"], dtype=float),
            e_y_true=np.asarray(d["e_y_true"], dtype=float),
            e_psi_true=np.asarray(d["e_psi_true"], dtype=float),
            meta=json.loads(str(d["meta"])),
            v_y_rear=(np.asarray(d["v_y_rear"], dtype=float)
                      if "v_y_rear" in d.files else None),
        )


def _inputs(t: float, i: int, stream: SensorStream) -> LocInputs:
    """One tick of LocInputs; a NaN lane measurement becomes None."""
    ey, ep = float(stream.lane_ey[i]), float(stream.lane_epsi[i])
    lane = LaneObs(ey, ep, t) if math.isfinite(ey) and math.isfinite(ep) else None
    obs = tuple(LandmarkObs(rho, beta, t) for rho, beta in stream.lm_obs[i])
    vy = 0.0 if stream.v_y_rear is None else float(stream.v_y_rear[i])
    return LocInputs(t=t, v_m=float(stream.v_m[i]), r_m=float(stream.r_m[i]),
                     lane=lane, landmarks=obs, v_y_rear=vy)


def replay(stream: SensorStream, track: MapLike, landmarks: Sequence[Landmark],
           cfg: LocConfig = LocConfig(), s0: float | None = None) -> ReplayResult:
    """Re-run the EKF offline, tick by tick, over a recorded stream.

    Measurements are stamped at the tick they were logged on.  s0 is the station
    prior; None means the origin, which keeps truth out of the replay (the online
    runner's own prior is the honest value to pass).
    """
    n = len(stream.t)
    if n == 0:
        raise ValueError("replay: empty stream")
    mem = loc_init(float(stream.t[0]), 0.0 if s0 is None else float(s0), cfg=cfg)
    lms = tuple(landmarks)
    est_s, est_ey, var_s, est_epsi = (np.empty(n) for _ in range(4))
    nis: list[float] = []
    n_acc = n_rej = 0
    for i in range(n):
        est, updates, mem = loc_step(_inputs(float(stream.t[i]), i, stream), mem,
                                     track, lms, cfg)
        est_s[i], est_ey[i], var_s[i], est_epsi[i] = est.s, est.e_y, est.var_s, est.e_psi
        for u in updates:
            if u.kind != "landmark":
                continue
            if u.accepted:
                n_acc += 1
                nis.append(u.nis)
            else:
                n_rej += 1
    return ReplayResult(est_s=est_s, est_ey=est_ey, var_s=var_s, nis_lm=tuple(nis),
                        n_rejected=n_rej, n_accepted=n_acc, est_epsi=est_epsi)


def nees_band(n: int, alpha: float = _ALPHA) -> tuple[float, float]:
    """Two-sided (1-alpha) band for the MEAN of n chi2(1) samples.

    Each normalised station error (s_est - s_true)^2 / var_s is chi2(1) under a
    consistent filter, so their mean is chi2(n)/n: the band is
    [chi2.ppf(alpha/2, n)/n, chi2.ppf(1 - alpha/2, n)/n].
    """
    if n < 1:
        raise ValueError("nees_band: n must be >= 1")
    return (float(stats.chi2.ppf(alpha / 2.0, n)) / n,
            float(stats.chi2.ppf(1.0 - alpha / 2.0, n)) / n)


def score(stream: SensorStream, result: ReplayResult) -> LocScore:
    """Ground-truth ATE (numpy only) and the consistency statistics of a replay."""
    n = len(result.est_s)
    if n == 0 or len(stream.s_true) != n:
        raise ValueError("score: est_s and s_true must have the same non-zero length")
    ds = result.est_s - stream.s_true[:n]
    de = result.est_ey - stream.e_y_true[:n]
    nees = float(np.mean(ds ** 2 / result.var_s))
    lo, hi = nees_band(n)
    return LocScore(
        ate_s_rms=float(np.sqrt(np.mean(ds ** 2))),
        ate_s_max=float(np.max(np.abs(ds))),
        ate_ey_rms=float(np.sqrt(np.mean(de ** 2))),
        nees_s_mean=nees,
        nis_lm_mean=float(np.mean(result.nis_lm)) if result.nis_lm else math.nan,
        consistency_ok=bool(lo <= nees <= hi),
        n=n,
    )
