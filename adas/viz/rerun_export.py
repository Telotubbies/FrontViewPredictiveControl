"""Interactive command centre: export a RunLog to a Rerun recording (.rrd).

Open with `rerun <file>.rrd` (viewer ships with rerun-sdk). Layout: top-down map + all signals
as time series + state/fault text log, all on one scrubbable `sim_time` timeline. Several runs
can be opened together for side-by-side comparison. [SIM-SURROGATE]
"""
from __future__ import annotations

from pathlib import Path as FsPath

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from adas.road.path import Path
from adas.sim.runner import RunLog
from adas.viz.scene import EGO_LENGTH, EGO_WIDTH, actor_box, boundary_polylines, box_corners

# (entity path, log column, scale) - scale converts to display units
SIGNALS = (
    ("lateral/e_y", "e_y", 1.0), ("lateral/e_psi_deg", "e_psi", 57.29578),
    ("steer/delta_deg", "delta", 57.29578), ("steer/delta_cmd_deg", "delta_cmd", 57.29578),
    ("speed/v_kmh", "v", 3.6), ("speed/v_target_kmh", "v_target", 3.6),
    ("speed/v_limit_kmh", "v_limit", 3.6),
    ("accel/a", "a", 1.0), ("accel/a_cmd", "a_cmd", 1.0), ("accel/aeb_a", "aeb_a", 1.0),
    ("accel/a_y", "a_y", 1.0), ("safety/gap", "gap", 1.0), ("safety/tlc", "tlc", 1.0),
    ("safety/lane_age", "lane_age", 1.0),
)
# localization panel (only for loc_mode="est" runs): derived from the logged columns
LOC_SIGNALS = ("loc/s_err", "loc/sigma_s", "loc/nis_lm", "loc/trust", "loc/degraded", "loc/lost")
TEXT_FIELDS = ("state", "lat_src", "lon_src", "aeb", "acc", "ldw", "reasons")


def _closed(poly: np.ndarray) -> np.ndarray:
    return np.vstack([poly, poly[:1]])


def _blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(rrb.Horizontal(
        rrb.Vertical(rrb.Spatial2DView(origin="/map", name="map"),
                     rrb.TextLogView(origin="/events", name="events"), row_shares=[3, 1]),
        rrb.Grid(*(rrb.TimeSeriesView(origin=f"/{g}", name=g) for g in
                   ("lateral", "steer", "speed", "accel", "safety", "loc"))),
        column_shares=[1, 1.4]))


def export_rerun(log: RunLog, path: Path, out_file: str | FsPath) -> FsPath:
    """Write a .rrd recording of the run; returns the output path."""
    if not log.rows.get("t"):
        raise ValueError(f"{log.scenario}: empty RunLog, nothing to export")
    out = FsPath(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream("adas_command_center", recording_id=f"{log.scenario}-s{log.seed}")
    rec.save(str(out), default_blueprint=_blueprint())
    rec.log("/map/road", rr.LineStrips2D(boundary_polylines(path), colors=[200, 200, 200]),
            static=True)
    t = log.col("t")
    times = rr.TimeColumn("sim_time", duration=t)
    for entity, col, scale in SIGNALS:
        if col in log.rows:
            vals = log.col(col).astype(float) * scale
            rec.send_columns(f"/{entity}", indexes=[times], columns=rr.Scalars.columns(scalars=vals))
    for entity, vals in _loc_signals(log).items():
        rec.send_columns(f"/{entity}", indexes=[times], columns=rr.Scalars.columns(scalars=vals))
    _log_scene_and_events(rec, log, path)
    rec.flush()
    return out


def _loc_signals(log: RunLog) -> dict[str, np.ndarray]:
    """Station error vs truth, 1-sigma, landmark NIS and the M9 flags; {} for GT-mode runs."""
    if "loc_var_s" not in log.rows or not np.any(log.col("loc_var_s").astype(float) > 0.0):
        return {}
    var_s = log.col("loc_var_s").astype(float)
    vals = (log.col("s_est").astype(float) - log.col("s").astype(float), np.sqrt(var_s),
            log.col("loc_nis").astype(float), log.col("loc_trust").astype(float),
            log.col("loc_deg").astype(float), log.col("loc_lost").astype(float))
    return dict(zip(LOC_SIGNALS, vals))


def _log_scene_and_events(rec: rr.RecordingStream, log: RunLog, path: Path) -> None:
    r = log.rows
    xs, ys, psis = log.col("x"), log.col("y"), log.col("psi")
    prev = None
    for i, t in enumerate(r["t"]):
        rec.set_time("sim_time", duration=t)
        ego = _closed(box_corners(xs[i], ys[i], psis[i], EGO_LENGTH, EGO_WIDTH))
        color = [79, 195, 247] if r["aeb"][i] == "NONE" else [229, 57, 53]
        rec.log("/map/ego", rr.LineStrips2D([ego], colors=[color], radii=0.15))
        boxes = [_closed(actor_box(path, s, l, ln, w)) for _id, s, l, ln, w, _v in r["actors"][i]]
        rec.log("/map/actors", rr.LineStrips2D(boxes, colors=[229, 115, 115], radii=0.15))
        cur = tuple(r[f][i] for f in TEXT_FIELDS)
        if cur != prev:
            level = "WARN" if r["state"][i] not in ("ENGAGED", "STANDBY", "INIT") else "INFO"
            rec.log("/events", rr.TextLog(" | ".join(f"{f}={v}" for f, v in zip(TEXT_FIELDS, cur)),
                                          level=level))
            prev = cur
