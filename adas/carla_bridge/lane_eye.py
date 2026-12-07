"""The ego camera as lane sensor of a CARLA run [SIM-CARLA, not validated].

The detector is guided by its OWN track of earlier camera measurements, never by the truth or by
the surrogate sensor, so a "shadow" run measures what a "control" run would get from the same
pose. The reference path stays the ego lane: lane keeping only, no lane change by camera.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import replace

from adas.carla_bridge.sensors import SensorRig
from adas.core.types import LaneEstimate, VehicleParams
from adas.perception.lane_cam import LaneCamConfig, detect_lane
from adas.sim.sensors import LaneTrack, track_lane

log_ = logging.getLogger("adas.carla_bridge.lane_eye")
CAMERA_MODES = ("off", "shadow", "control")
CAM_COLUMNS = ("cam_ok", "cam_ey", "cam_epsi", "cam_kappa", "cam_ms")
T_REACQUIRE = 0.5              # [s] a track older than this no longer guides the detector


class LaneEye:
    def __init__(self, rig: SensorRig, p: VehicleParams,
                 cfg: LaneCamConfig = LaneCamConfig(), points_fn=None) -> None:
        self.rig, self._p, self._cfg = rig, p, cfg
        self._points_fn = points_fn            # learned marking front end (perception/lane_learned.py)
        self._track = LaneTrack()
        self.trace: list[tuple[float, ...]] = []        # one CAM_COLUMNS row per call
        self.prior_guided = False      # the last look() was guided by the HD-map prior, not by the own track

    def look(self, frame: int | None, t: float, v: float, delta: float,
             prior: LaneEstimate | None = None) -> LaneEstimate | None:
        """Lane of the current image; None without an image or without usable markings.

        `prior` (opt-in, sensor-only runs): a lane predicted from the HD map at the localized
        pose. It guides the detector, with wider jump gates, whenever the own track is stale."""
        image = self.rig.take(frame) if frame is not None else None
        if image is None and frame is not None:
            log_.warning("lane camera: no image for frame %d (t=%.2f s)", frame, t)
        start = time.perf_counter()
        pred = track_lane(None, self._track, t, v, delta, self._p)
        fresh = pred.est is not None and t - pred.est.t_meas <= T_REACQUIRE
        cfg, guide = self._cfg, pred.est if fresh else None
        self.prior_guided = guide is None and prior is not None
        if guide is None and prior is not None:
            guide, cfg = prior, replace(self._cfg, jump_ey=1.2, jump_epsi=0.2, jump_kappa=0.03)
        est = None if image is None else detect_lane(image.rgb, t, cfg, guide, self._points_fn)
        self._track = track_lane(est, pred, t, v, delta, self._p)
        ms = 1e3 * (time.perf_counter() - start)
        self.trace.append((0.0, math.nan, math.nan, math.nan, ms) if est is None
                          else (1.0, est.e_y, est.e_psi, est.kappa, ms))
        return est
