"""Closed-loop CARLA 1.0 runner: the FULL adas stack drives CARLA [SIM-CARLA, not validated].

One tick is the surrogate runner's tick with CARLA as the world:

  CARLA truth -> WorldObs (adas/carla_bridge/world.py) -> pipeline.stack_step -> pedals/steer
  -> world.tick()

No part of the stack is duplicated here. Perception (lane measurement + lane tracker,
localization EKF + M9 map trust), the feature layer (AEB, ACC, LDW, TSR), the monitors, the
supervisor and the arbiter all run inside stack_step - the same code adas/sim/runner.py drives.
What differs from the surrogate run is only (a) where the truth comes from (CARLA, not the
surrogate plant), (b) that the command becomes a pedal/steer pair instead of a PlantState
integration step, and (c) that perception is still the SURROGATE sensor model (measure_lane /
measure_objects / measure_landmarks) fed with CARLA truth. By default a CARLA run therefore
exercises the controllers and stack logic against CARLA physics, not perception.

--camera shadow|control detects the lane in the ego camera image (adas/perception/lane_cam.py).
shadow only logs it next to the truth (cam_* columns); control steers with it instead of the
surrogate lane measurement. Objects and landmarks stay surrogate in every mode.

Before the loop the ego is placed at spawn point --spawn-index and, for --e-y0 > 0, teleported
that many metres along the right lane normal (e_y > 0 = right of the lane centre), then held at
zero control for `settle_s` so the body settles. The reference path is built from the lane under
the MAP spawn point (route_start_waypoint) with a 5 m lead-in behind the ego
(route_with_lead_in, so the projected station is never clamped at the route start) and
path_along_lane (branch rule in bridge.branch_choice); the route label is logged.

Logged columns = the surrogate RunLog columns (the runner's own row writer is reused, so the
columns cannot drift) plus end_reason (time|path_end|shutdown|collision) and expected_ticks.
--npc N spawns N traffic-manager NPCs ahead in the ego and adjacent lanes; --lead-brake T makes
the closest lead brake at full pedal from t = T (autopilot off) to exercise AEB; --loc gt|est
switches the localization chain to the EKF with synthetic landmarks every 25 m.

--vru {none,pedestrian,cyclist} --vru-ttc T (default 4 s) spawns ONE vulnerable road user at the
right side of the ego lane that crosses it at a constant PROPOSED speed (pedestrian 5 km/h,
cyclist 15 km/h). Its crossing station is v_set * T ahead of the ego, i.e. where the ego would
be T seconds after the start at cruise speed; the crossing starts on the first tick the ego is
only l0 / VRU speed from it at its measured speed (adas/carla_bridge/world.py VruPlan/
crossing_due), so the VRU reaches the lane centre as the ego arrives - the ego starts every run
from rest, so a crossing timed from t = 0 alone would be over before it got there. l0 is the
lane half width + 1.5 m by default (the sudden-emergence geometry); --vru-t-vis T makes
l0 = u * T instead, so the VRU starts moving and visible T seconds before the ego arrives. A
--vru run logs the extra per-tick columns vru_t/vru_s/vru_l/vru_gap and the metadata
vru/vru_ttc/vru_t_vis/vru_start_t/vru_cross_s. The pedestrian is driven with
carla.WalkerControl and the bicycle with carla.Actor.set_target_velocity, every tick, in
synchronous mode; the VRU actors are destroyed by the run (also on an exception), the session's
own actors by the session.

--rerun [file.rrd] writes a Rerun recording of the run through adas/viz/rerun_export.py.
Without a file argument it saves to <out>/run.rrd (out defaults under carla_runs/).

[SIM-CARLA, not validated] Closed-loop numbers from this file are simulation output of a
surrogate stack on CARLA physics, not a validated result.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path as FsPath
from typing import TYPE_CHECKING

import numpy as np

from adas.carla_bridge.bridge import (
    DT_DEFAULT,
    AccelMapConfig,
    CarlaSession,
    control_from_command,
    effective_max_steer_deg,
    path_along_lane,
    plant_state_from_truth,
    route_label,
    route_start_waypoint,
    route_with_lead_in,
)
from adas.carla_bridge.lane_eye import CAM_COLUMNS, CAMERA_MODES, LaneEye
from adas.carla_bridge.lights import LightEye, route_lights
from adas.carla_bridge.sensors import SensorConfig, SensorRig
from adas.carla_bridge.world import (
    VRU_KINDS,
    CarlaWorld,
    VruRig,
    bumper_stations,
    route_signs,
    ego_lane_width,
    read_ego,
    synthetic_poles,
    truth_gap,
    vru_lateral_start,
    vru_plan,
    vru_speed,
)
from adas.control.common import make_lateral_input
from adas.hmi.cluster import write_wav
from adas.localization.replay import nees_band
from adas.core.types import ObjectKind
from adas.road.path import Path
from adas.sim.metrics import Check, evaluate_run
from adas.sim.pipeline import (
    LOC_MODES,
    StackConfig,
    StackSetup,
    stack_init,
    stack_setup,
    stack_step,
)
from adas.sim.runner import LOC_RNG_STREAM, RunConfig, RunLog, _log_tick
from adas.sim.scenario import Criteria, Scenario

if TYPE_CHECKING:
    from adas.viz.live_link import LiveSession

log_ = logging.getLogger("adas.carla_bridge.run_carla")

PATH_END_MARGIN = 5.0          # [m] stop before the reference path runs out
BRAKE_LAMP_A = -0.3             # [m/s^2] PROPOSED: the brake lamp is on below this command
ROUTE_LEAD_IN_M = 5.0          # [m] the path starts this far behind the spawn point
OBJECT_SOURCES = ("truth", "ai")
CAM_DROP_BURST = 10            # [ticks] length of one --cam-drop-every outage (0.5 s at 20 Hz)
DEFAULT_OUT_ROOT = "B:/06_Media/ADAS_CommandCenter/carla_runs"
CARLA_CRITERIA = Criteria(e_y_rms=0.20, e_y_max=0.50, a_y_max=3.0)
META_COLUMNS = ("end_reason", "expected_ticks", "route", "steer_source", "npc_spawned",
                "loc_mode", "vru", "vru_ttc", "vru_start_t", "vru_t_vis", "vru_cross_s",
                "vru_t_cross", "seed", "weather", "cam_light_errors")
VRU_COLUMNS = ("vru_t", "vru_s", "vru_l", "vru_gap")     # per tick, --vru runs only
VRU_VIS_STEP_S = 0.25          # [s] search step when the visible spot is blocked
VRU_TTC_DEFAULT = 4.0          # [s] PROPOSED encounter time of the VRU crossing
# The RunLog columns a metrics check reads; a missing one makes the evaluation not_applicable.
METRIC_COLUMNS = ("t", "state", "e_y", "a", "gap", "a_y", "ldw", "v", "v_target", "writes",
                  "delta_cmd", "aeb", "aeb_a", "reasons")
COLUMNS = ("t", "state", "state_pre", "tr", "e_y", "e_psi", "kappa", "s", "v", "v_target",
           "v_limit", "delta_cmd", "delta", "a_cmd", "a", "a_y", "v_y", "r", "lat_src",
           "lon_src", "aeb", "aeb_a", "fcw", "acc", "ldw", "tlc", "gap", "writes", "lane_age",
           "reasons", "wall", "x", "y", "psi", "actors", "collided", "lane_ey_m",
           "lane_epsi_m", "lane_kappa_m", "s_est", "loc_var_s", "loc_trust", "loc_deg",
           "loc_lost", "loc_nis", "n_lm", "lm_obs", "v_m", "r_m", "v_y_rear", "e_y_est",
           "beh", "beh_lane", "beh_dir", "e_y_ref", "indicator_cmd",
           "hmi_level", "hmi_reason", "request_rmf", "hazard_lights", "driver_torque", "override",
           "fcw_on", "fcw_lead_unavoidable", "sig_color", "sig_gap", "sig_id", "sig_stop",
           "sig_ran_red", "solid_left", "solid_right")


@dataclass(frozen=True, slots=True)
class LoopConfig:
    """One CARLA run. The stack's own config is `stack`; dt is shared by both."""
    dt: float = DT_DEFAULT
    v_set: float = 13.9                  # [m/s] requested cruise speed
    seconds: float = 30.0
    spawn_index: int = 0                 # exact map spawn point, no fallback
    seed: int = 0                        # surrogate sensor noise and traffic manager (SIM-05)
    weather: str | None = None           # carla.WeatherParameters preset; None keeps the server's
    signs: bool = False                  # feed the map's speed-limit signs to TSR
    lights: bool = False                 # stop at red/yellow traffic lights (simulator truth)
    e_y0: float = 0.0                    # [m] initial lateral offset, > 0 = right of centre
    settle_s: float = 1.0                # [s] zero-control hold after spawn/teleport
    path_length: float = 0.0             # 0 -> v_set * seconds + 150 m
    path_ds: float = 1.0                 # [m] waypoint spacing of the reference path
    npc: int = 0                         # NPC vehicles, traffic manager autopilot
    loc: str = "gt"                      # "gt" | "est" (Frenet EKF + M9 map trust)
    lead_brake_t: float | None = None    # [s] full-pedal brake of the closest lead NPC
    vru: str = "none"                    # "none" | "pedestrian" | "cyclist": one crossing VRU
    vru_ttc: float = VRU_TTC_DEFAULT     # [s] ego arrival at the crossing point after t = 0
    vru_t_vis: float = 0.0               # [s] visible-crossing lead time (0 = sudden emergence)
    camera: str = "off"                  # "off" | "shadow" (logged) | "control" (steers)
    stack: StackConfig = StackConfig()   # the ADAS stack configuration
    accel_map: AccelMapConfig = AccelMapConfig()
    twin: bool = False                   # opt-in digital twin hook (CAN-FD + AI + Shield)
    ai_backend: str = "auto"
    ai_model: str = ""
    can_drop_every: int = 0
    imm_tracker: bool = False            # opt-in IMM tracker in the twin hook
    object_source: str = "truth"         # "truth" | "ai": tracked AI detections drive the stack
    sensor_only: bool = False            # config R: GNSS/IMU/wheel/camera/LiDAR/radar + HD map only
    so_opts: tuple[str, ...] = ()        # config R opt-ins (sensor_only.SO_OPTS), e.g. "gnss-bias"
    cam_drop_every: int = 0              # AI camera fault: blank CAM_DROP_BURST ticks every N (0 = off)

    def __post_init__(self) -> None:
        if self.object_source not in OBJECT_SOURCES:
            raise ValueError(f"LoopConfig.object_source must be one of {OBJECT_SOURCES}, "
                             f"got {self.object_source!r}")
        if self.object_source == "ai" and not (self.twin and self.camera != "off" and self.ai_model):
            raise ValueError("object_source='ai' needs twin, a camera mode and an ai_model")
        if self.object_source == "ai" and not self.imm_tracker:
            raise ValueError("object_source='ai' needs imm_tracker (the legacy tracker feeds "
                             "unconfirmed single-hit tracks to the stack)")
        if self.cam_drop_every and self.cam_drop_every <= CAM_DROP_BURST:
            raise ValueError(f"cam_drop_every must be 0 or > {CAM_DROP_BURST} (burst length)")
        if self.loc not in LOC_MODES:
            raise ValueError(f"LoopConfig.loc must be one of {LOC_MODES}, got {self.loc!r}")
        if self.vru not in VRU_KINDS:
            raise ValueError(f"LoopConfig.vru must be one of {VRU_KINDS}, got {self.vru!r}")
        if self.camera not in CAMERA_MODES:
            raise ValueError(f"LoopConfig.camera must be one of {CAMERA_MODES}, "
                             f"got {self.camera!r}")
        # At a fork the camera can follow the other branch: in CARLA (Town04, spawn 23) the car
        # left the route by 157 m while ENGAGED, because nothing compares lane and map in gt mode.
        if self.camera == "control" and self.loc != "est":
            raise ValueError("LoopConfig.camera='control' needs loc='est' (M9 compares the "
                             "camera lane with the map)")
        if not self.vru_ttc > 0.0:
            raise ValueError(f"LoopConfig.vru_ttc must be > 0, got {self.vru_ttc!r}")
        if not self.vru_t_vis >= 0.0:
            raise ValueError(f"LoopConfig.vru_t_vis must be >= 0, got {self.vru_t_vis!r}")
        # Review M3: two dt values can silently disagree (an MPC integrating at a different dt
        # than the world ticks). The MPC dt is the one that must match the world tick.
        if not math.isclose(self.dt, self.stack.mpc.dt):
            raise ValueError(f"LoopConfig.dt={self.dt} != MpcConfig.dt={self.stack.mpc.dt}")
        if not math.isclose(self.dt, self.stack.dt):
            raise ValueError(f"LoopConfig.dt={self.dt} != StackConfig.dt={self.stack.dt}")


def carla_scenario(name: str, path: Path | None, cfg: LoopConfig, v0: float = 0.0,
                   poles: tuple[tuple[float, float], ...] = ()) -> Scenario:
    """Scenario view of a CARLA run: the fields stack_setup and the metrics checks read."""
    return Scenario(name=name, road=lambda: path, v0=v0, v_set=cfg.v_set,
                    t_end=cfg.seconds, poles=poles, criteria=CARLA_CRITERIA)


def _settle(sess: CarlaSession, cfg: LoopConfig) -> None:
    """Hold zero control for settle_s so a teleported body drops onto its wheels before the
    stack engages; without it the first e_y sample is the mid-air pose."""
    zero = control_from_command(0.0, 0.0, sess.max_steer_deg, cfg.accel_map)
    for _ in range(max(0, int(round(cfg.settle_s / cfg.dt)))):
        sess.apply_control(zero)
        sess.world.tick()
    _revive_npcs(sess, zero)


def _moving(a) -> bool:
    v = a.get_velocity()
    return math.hypot(v.x, v.y) > 0.5


def _revive_npcs(sess: CarlaSession, zero, ticks: int = 40) -> None:
    """A long-lived server sometimes leaves every autopilot NPC frozen: re-register them with the TM once."""
    if not sess.npcs or sum(_moving(a) for a in sess.npcs) * 2 >= len(sess.npcs):
        return
    log_.warning("%d of %d NPCs are standing after the settle: re-registering them with the traffic manager",
                 sum(not _moving(a) for a in sess.npcs), len(sess.npcs))
    port = sess._tm.get_port()
    for a in sess.npcs:
        a.set_autopilot(False, port)
        a.set_autopilot(True, port)
    for _ in range(ticks):
        sess.apply_control(zero)
        sess.world.tick()


def _actor_snap(actors: tuple) -> tuple:
    """The runner's per-tick actor tuple (id, s_rear, l, length, width, v)."""
    return tuple((a.track_id, a.s_rear, a.l, a.length, a.width, a.v) for a in actors)


def make_vru(sess: CarlaSession, path: Path, cfg: LoopConfig, s_front: float) -> VruRig:
    """Spawn the --vru actor with the geometry of --vru-ttc / --vru-t-vis.

    A blocked sudden-emergence spot fails loudly (the caller reports the failed run). A blocked
    VISIBLE spot (u * t_vis may be off the carriageway) moves towards the lane in VRU_VIS_STEP_S
    steps while it is still further out than the sudden-emergence spot; the achieved lead time is
    logged as vru_t_cross.
    """
    lane_width = ego_lane_width(sess)
    l_edge, u, t_vis = vru_lateral_start(lane_width), vru_speed(cfg.vru), cfg.vru_t_vis
    plan = vru_plan(s_front, cfg.v_set, cfg.vru_ttc, l_edge, u, t_vis)
    rig = VruRig(sess, path, cfg.vru, plan)
    spawned = rig.spawn()
    while not spawned and u * (t_vis - VRU_VIS_STEP_S) > l_edge:
        t_vis -= VRU_VIS_STEP_S
        plan = vru_plan(s_front, cfg.v_set, cfg.vru_ttc, l_edge, u, t_vis)
        rig = VruRig(sess, path, cfg.vru, plan)
        spawned = rig.spawn()
    if not spawned:
        raise RuntimeError(f"VRU spawn blocked at s={plan.s:.1f} m, l={plan.l0:.1f} m")
    log_.info("vru %s: crossing s=%.1f m l0=%.1f m u=%.2f m/s (starts when the ego is %.2f s "
              "away)", cfg.vru, plan.s, plan.l0, plan.u, plan.t_cross)
    return rig


# Camera-control EKF / M9 values from the tuning recording Town04_Opt_0 (not the campaign routes):
# e_y sd 0.04 m and e_psi sd 0.008 rad, times about 4 because the errors of successive images are
# correlated (assumed 0.4 s) while the EKF takes each as new; kappa_mismatch is above the p95 0.0067.
CAM_SIGMA_EY, CAM_SIGMA_EPSI, CAM_KAPPA_MISMATCH = 0.15, 0.03, 0.007
# Chosen AFTER seeing the fork and shoulder runs of campaign B: those routes are not hold-out.
CAM_GATE_EY = 0.5


def run_stack(cfg: LoopConfig) -> StackConfig:
    """The stack configuration of a CARLA run (localization mode, wall time, camera noise)."""
    stack = replace(cfg.stack, loc_mode=cfg.loc, measure_compute=True,
                    signals_enabled=cfg.stack.signals_enabled or cfg.lights)
    if cfg.camera != "control":
        return stack
    return replace(stack, cam_gate_ey=CAM_GATE_EY,
                   loc=replace(stack.loc, sigma_ey_meas=CAM_SIGMA_EY, sigma_epsi_meas=CAM_SIGMA_EPSI),
                   loc_monitor=replace(stack.loc_monitor, kappa_mismatch=CAM_KAPPA_MISMATCH))


def _path_mapper(path: Path, s_hint: float):
    """World (x, y) -> path (s, l): the frame of the truth actors, for the shadow comparison."""
    def to_path(x: float, y: float) -> tuple[float, float]:
        f = path.project(x, y, 0.0, s_hint)
        return float(f.s), float(f.e_y)
    return to_path


def _lead_info(obs, gap: float, p) -> tuple[float, bool]:
    """(speed, is VRU) of the actor that truth_gap measured; no lead -> (obs.v, False)."""
    if not math.isfinite(gap):
        return obs.v, False
    best = None
    for a in obs.actors:
        if abs(a.l - obs.ego_l) >= 0.5 * (a.width + p.width) or a.s_rear + a.length <= obs.s_back:
            continue
        d = max(a.s_rear - obs.s_front, 0.0)
        if best is None or d < best[0]:
            best = (d, a)
    if best is None:
        return obs.v, False
    # a cyclist is a VEHICLE kind here (see world.actor_kind); only walkers are detectable as VRU
    return float(best[1].v), best[1].kind == ObjectKind.PEDESTRIAN


def actors_from_tracks(tracks, to_path) -> tuple:
    """Tracker output (world x, y, vx, vy) -> ActorTruth in the path frame, for object_source='ai'.

    shortcut: v is the track speed magnitude, not its path-tangent component (fine on a lane).
    """
    from adas.sim.sensors import ActorTruth
    out = []
    for tr in tracks:
        if tr.cls.value == "traffic_light":
            continue
        s, l = to_path(tr.x, tr.y)
        kind = ObjectKind.PEDESTRIAN if tr.cls.value == "pedestrian" else ObjectKind.VEHICLE
        out.append(ActorTruth(tr.track_id, s - 0.5 * tr.length, l, math.hypot(tr.vx, tr.vy), 0.0,
                              tr.length, tr.width, kind))
    return tuple(out)


def _twin_ai(cfg: LoopConfig, eye: LaneEye | None, frame: int | None):
    """AI detections on the frame the lane eye already grabbed: (objs, latency ms, backend)."""
    # TODO(M4): --seg-model plugs in here (objects_from_seg -> PerceivedObj3D)
    if not cfg.ai_model or eye is None or frame is None:
        return (), 0.0, ""
    from adas.perception.ai_detector import AIDetectorConfig, _default_detector, detect_frame
    from adas.viz.camera_math import intrinsics
    img = eye.rig.take(frame)               # same buffered frame as the lane eye, no new read
    if img is None:
        return (), 0.0, ""
    acfg = AIDetectorConfig(backend=cfg.ai_backend, model_path=cfg.ai_model)
    h, w = img.rgb.shape[:2]
    xyz = img.lidar[:, :3].astype(float)    # sensor frame -> world, as detect_frame expects
    world_pts = xyz @ img.lidar_to_world[:3, :3].T + img.lidar_to_world[:3, 3]
    try:    # the twin is a shadow display: a model fault must not stop the closed loop
        objs, ms = detect_frame(img.rgb, intrinsics(w, h, SensorConfig().fov), img.cam_to_world,
                                acfg, world_pts)
    except Exception as exc:  # noqa: BLE001  (ONNX shape, CUDA OOM, ...)
        log_.warning("twin AI detector failed at frame %s: %s", frame, exc)
        return (), 0.0, "error"
    return objs, ms, _default_detector(acfg).active_backend


def _drive(sess: CarlaSession, world: CarlaWorld, path: Path, setup: StackSetup,
           stack_cfg: StackConfig, cfg: LoopConfig, run_log: RunLog,
           live: LiveSession | None = None, eye: LaneEye | None = None,
           light_eye: LightEye | None = None) -> str:
    """The closed loop; returns the end reason (time|path_end|shutdown|collision)."""
    rng = np.random.default_rng(cfg.seed)
    rng_loc = np.random.default_rng((cfg.seed, LOC_RNG_STREAM))
    s_hint = 0.0          # a GLOBAL first projection snaps to the far end of a looping route
    #                       (Town10: s0 = 781 m -> instant path_end); keep the hint at the start
    ego = read_ego(sess)
    inp = make_lateral_input(plant_state_from_truth(ego.truth, ego.delta), path, cfg.stack.p,
                             s_hint)
    mem = stack_init(setup, stack_cfg, rng_loc, inp.rear.s)
    twin_cfg = twin_state = None
    ai_actors: tuple = ()
    if cfg.twin:
        from adas.sim.twin_hook import twin_carla_init, twin_carla_tick
        twin_cfg, twin_state = twin_carla_init(
            cfg.ai_backend, cfg.ai_model if eye is not None else "", cfg.can_drop_every)
        if cfg.imm_tracker and hasattr(twin_cfg, "tracker"):
            twin_cfg = replace(twin_cfg, tracker="imm")
    for k in range(max(1, int(math.floor(cfg.seconds / cfg.dt + 1e-9)))):
        t = k * cfg.dt
        ego = read_ego(sess)
        inp = make_lateral_input(plant_state_from_truth(ego.truth, ego.delta), path,
                                 cfg.stack.p, s_hint)
        if inp.rear.s >= path.length - PATH_END_MARGIN:
            return "path_end"
        s_hint = inp.rear.s
        obs = world.obs(t, k, inp, ego)
        if eye is not None:                        # iteration 0 predates the first image
            frame = sess.world.get_snapshot().frame if k > 0 else None
            lane = eye.look(frame, t, obs.v, obs.delta)
            if light_eye is not None:
                light_eye.look(frame, obs.signals, obs.s_front, cfg.stack.signal.d_look)
            if cfg.camera == "control":
                obs = replace(obs, camera=True, lane_cam=lane)
        obs_stack = replace(obs, actors=ai_actors) if cfg.object_source == "ai" else obs
        out, mem = stack_step(obs_stack, mem, setup, stack_cfg, rng, rng_loc)
        if out.cmd is None:                        # SHUTDOWN: nothing may be written
            return "shutdown"
        sess.apply_control(control_from_command(out.cmd.delta, out.cmd.accel,
                                                effective_max_steer_deg(sess.max_steer_deg,
                                                                        obs.v),
                                                cfg.accel_map,
                                                out.cmd.hand_brake))
        sess.set_lights(out.cmd.indicator, out.cmd.hazard, out.cmd.accel < BRAKE_LAMP_A)
        plant = plant_state_from_truth(ego.truth, ego.delta, ego.a)
        gap = truth_gap(obs.actors, obs.s_front, obs.s_back, obs.ego_l, cfg.stack.p)
        _log_tick(run_log, obs, out, plant, _actor_snap(obs.actors), 1, gap, sess.collided)
        twin_payload = None
        if cfg.twin and twin_state is not None and twin_cfg is not None:
            ai_objs, ai_ms, ai_name = _twin_ai(cfg, eye, frame if eye is not None else None)
            if cfg.cam_drop_every and k % cfg.cam_drop_every < CAM_DROP_BURST:
                ai_objs = ()                      # camera outage: the tracker coasts
            lead_v, lead_vru = _lead_info(obs, gap, cfg.stack.p)
            twin_state, twin_payload = twin_carla_tick(
                twin_state, twin_cfg, obs, out, cfg.dt, ai_objs, ai_ms, ai_name,
                _path_mapper(path, s_hint), gap if math.isfinite(gap) else math.nan,
                lead_v - obs.v, lead_vru, ai_enabled=bool(cfg.ai_model))
            if cfg.object_source == "ai":       # drives the NEXT tick (one tick of latency)
                ai_actors = actors_from_tracks(twin_state.tracker.tracks,
                                               _path_mapper(path, s_hint))
        if live is not None:                        # sensor frame of this snapshot, before the tick
            live.step(sess, run_log.rows, twin=twin_payload)
        world.log_vru(obs)
        world.brake_lead(t, obs.s_front, obs.ego_l)
        world.step_vru(obs)                         # before the tick: acts on the next frame
        sess.world.tick()
        if sess.collided and not run_log.collided:  # contact happened in this tick
            run_log.collided = True
            run_log.rows["collided"][-1] = True
            return "collision"
    return "time"


def _drive_sensor_only(sess, world, path, setup, cfg, run_log, start, live=None):
    """Config R loop (adas/carla_bridge/sensor_only.py); owns and closes its sensor rig."""
    from adas.carla_bridge import sensor_only as so
    # loc stays "gt": the station comes from the sensor EKF (obs.truth is ESTIMATED here); the
    # stack's own Frenet EKF/M9 needs landmarks that only synthetic poles provide (leak L19).
    stack = replace(run_stack(cfg), measure_compute=False)
    rig = so.SensorOnlyRig(sess, SensorConfig(dt=cfg.dt))
    try:
        opts = so.SoOptions.from_names(cfg.so_opts)
        eye = LaneEye(rig, cfg.stack.p, points_fn=so.make_lane_points_fn() if opts.lane_net else None)
        heads = so.light_heads(sess.map, route_lights(path, start, walk=cfg.path_ds)) \
            if cfg.lights else {}
        oracle = so.TruthOracle(sess, world, path, cfg.stack.p)
        if opts.learned_pred:
            from pathlib import Path as _P
            from adas.prediction.learned import LatticePredictor, LearnedPredictor
            wf = _P("~/fvpc_models/pred/mtr_lite.pth").expanduser()
            if wf.exists():
                stack = replace(stack, prediction=True, pred_fn=LatticePredictor(path, LearnedPredictor(str(wf))))
            else:
                log_.warning("learned-pred requested but %s is missing: IDM/CTRV predictor", wf)
        lloc, lodo = so.make_lidar_loc(sess.map_name, opts)
        pp = so.make_pp_detector(surround=opts.pp_surround) if opts.pp_det else None
        lc = so.LaneChangeTable.build(path, sess.map, sess.carla) if opts.map_lane_change else None
        return so.drive(sess, world, path, setup, stack, cfg, run_log, rig, eye, oracle, heads,
                        opts=opts, lloc=lloc, lodo=lodo, pp=pp, lc_table=lc, live=live)
    finally:
        errs = rig.close()
        if errs:
            log_.warning("sensor-only rig cleanup: %s", "; ".join(errs))


def _as_col(values: list) -> np.ndarray:
    """Numeric when possible, else the natural dtype (str -> unicode, ragged -> object)."""
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        pass
    try:
        return np.asarray(values)
    except ValueError:                      # ragged per-tick lists (landmarks, actor snaps)
        return np.asarray(values, dtype=object)


def _run_columns(run_log: RunLog, vru: VruRig | None, end: str,
                 cfg: LoopConfig, eye: LaneEye | None = None,
                 light_eye: LightEye | None = None) -> dict[str, np.ndarray]:
    """The logged table plus the run-level metadata columns and the VRU trace columns."""
    cols = {name: _as_col(values) for name, values in run_log.rows.items()}
    if vru is not None:                          # logged by the VRU rig, one row per tick
        trace = np.asarray(vru.trace, dtype=float).reshape(-1, len(VRU_COLUMNS))
        for i, name in enumerate(VRU_COLUMNS):
            cols[name] = trace[:, i]
    if eye is not None:                          # a SHUTDOWN tick is seen but not logged
        seen = np.asarray(eye.trace, dtype=float).reshape(-1, len(CAM_COLUMNS))
        for i, name in enumerate(CAM_COLUMNS):
            cols[name] = seen[:len(cols["t"]), i]
    if light_eye is not None:                    # colour read from the image, never fed to the stack
        seen = light_eye.trace[:len(cols["t"])]
        cols["cam_sig_color"] = np.array([c for c, _ in seen], dtype=object)
        cols["cam_sig_conf"] = np.array([q for _, q in seen], dtype=float)
        cols["cam_light_errors"] = np.array([float(light_eye.errors)], dtype=float)
    cols["end_reason"] = np.array([end], dtype=object)
    cols["expected_ticks"] = np.array([max(1, int(math.floor(cfg.seconds / cfg.dt + 1e-9)))],
                                      dtype=float)
    cols["route"] = np.array([str(run_log.meta.get("route", ""))], dtype=object)
    cols["steer_source"] = np.array([str(run_log.meta.get("steer_source", ""))], dtype=object)
    cols["npc_spawned"] = np.array([float(run_log.meta.get("npc", 0))], dtype=float)
    cols["loc_mode"] = np.array(["sensor-ekf" if cfg.sensor_only else cfg.loc], dtype=object)
    cols["vru"] = np.array([cfg.vru], dtype=object)
    cols["seed"] = np.array([cfg.seed], dtype=float)
    cols["weather"] = np.array([cfg.weather or "server"], dtype=object)
    cols["vru_ttc"] = np.array([cfg.vru_ttc if cfg.vru != "none" else math.nan], dtype=float)
    cols["vru_start_t"] = np.array([vru.started_t if vru is not None else math.nan], dtype=float)
    cols["vru_t_vis"] = np.array([cfg.vru_t_vis if cfg.vru != "none" else math.nan], dtype=float)
    cols["vru_t_cross"] = np.array([vru.plan.t_cross if vru is not None else math.nan],
                                   dtype=float)
    cols["vru_cross_s"] = np.array([vru.plan.s if vru is not None else math.nan], dtype=float)
    return cols


def run(host: str = "127.0.0.1", port: int = 2000, map_name: str | None = "Town04_Opt",
        cfg: LoopConfig = LoopConfig(),
        rerun: str | FsPath | None = None, live: str | None = None) -> dict[str, np.ndarray]:
    """Drive one closed-loop run and return the logged columns (see COLUMNS).

    With `rerun` set, also write a Rerun recording of the run to that path.
    """
    run_log = RunLog(f"carla_{map_name}", cfg.seed, cfg.dt)
    path, end = None, "time"
    vru: VruRig | None = None
    session: LiveSession | None = None
    eye: LaneEye | None = None
    light_eye: LightEye | None = None
    with CarlaSession(host, port, map_name, dt=cfg.dt, spawn_index=cfg.spawn_index,
                      npc_count=cfg.npc, seed=cfg.seed, weather=cfg.weather) as sess:
        if cfg.e_y0 != 0.0:
            sess.teleport_lateral(cfg.e_y0)
        _settle(sess, cfg)
        length = cfg.path_length or cfg.v_set * cfg.seconds + 150.0
        lane = route_start_waypoint(sess.map, sess.spawn_transform)
        start = route_with_lead_in(lane, ROUTE_LEAD_IN_M)
        path = path_along_lane(start, length + ROUTE_LEAD_IN_M, cfg.path_ds)
        world = CarlaWorld(sess, path, cfg.stack.p, v0=read_ego(sess).truth.v, npc=cfg.npc,
                           lead_brake_t=cfg.lead_brake_t, poles=synthetic_poles(path.length),
                           signs=route_signs(path, start, path.length) if cfg.signs else (),
                           lights=route_lights(path, start, walk=cfg.path_ds) if cfg.lights else (),
                           d_look=cfg.stack.signal.d_look)
        world.spawn()
        ego0 = read_ego(sess)
        inp0 = make_lateral_input(plant_state_from_truth(ego0.truth, ego0.delta), path,
                                  cfg.stack.p, 0.0)
        setup = stack_setup(carla_scenario(run_log.scenario, path, cfg, ego0.truth.v,
                                           world.poles), path)
        if cfg.vru != "none":
            vru = make_vru(sess, path, cfg, bumper_stations(inp0.rear.s, cfg.stack.p)[0])
            world.vru = vru
        if cfg.camera != "off":
            eye = LaneEye(SensorRig(sess, SensorConfig(dt=cfg.dt)), cfg.stack.p)
            if cfg.lights:
                light_eye = LightEye(eye.rig, sess.world, SensorConfig().fov)
        if live:
            from adas.viz.live_link import start_live  # needs Pillow, only for --live
            session = start_live(sess, live, path, cfg.dt, eye.rig if eye else None,
                                fsd=os.environ.get("FVPC_FSD") == "1")  # opt-in FSD layers
        sensor_state = None
        try:
            if cfg.sensor_only:
                end, sensor_state = _drive_sensor_only(sess, world, path, setup, cfg, run_log, start,
                                                       live=session)
            else:
                end = _drive(sess, world, path, setup, run_stack(cfg), cfg, run_log,
                             session, eye, light_eye)
        finally:                                    # rig/sender first, then the VRU, then the session
            if session is not None:
                session.close()
            if eye is not None:
                eye_errors = eye.rig.close()
                if eye_errors:
                    log_.warning("CARLA lane camera cleanup: %s", "; ".join(eye_errors))
            if vru is not None:
                vru_errors = vru.close()
                if vru_errors:
                    log_.warning("CARLA VRU cleanup: %s", "; ".join(vru_errors))
        run_log.meta.update(route=route_label(start), npc=len(world.npc_ids),
                            steer_source=sess.steer_source, end_reason=end)
    errors = sess.cleanup_errors                 # set by the close() that just ran
    if errors:
        log_.warning("CARLA cleanup: %s", "; ".join(errors))
    cols = _run_columns(run_log, vru, end, cfg, eye, light_eye)
    if cfg.sensor_only and sensor_state is not None:
        for name, vals in sensor_state.extra.items():
            cols[f"so_{name}"] = _as_col(vals[:len(cols["t"])])
    if rerun is not None and path is not None:
        write_rerun(cols, path, rerun)
    return cols


def write_run(cols: dict[str, np.ndarray], out_dir: str | FsPath) -> tuple[FsPath, FsPath]:
    """Write the column table to run.npz/run.csv and META_COLUMNS to run.meta.json."""
    out = FsPath(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz, csv_path = out / "run.npz", out / "run.csv"
    table = {k: v for k, v in cols.items() if k not in META_COLUMNS}
    np.savez(npz, **table)
    keys = list(table)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(keys)
        writer.writerows(zip(*(table[k] for k in keys)))
    meta = {k: [str(x) for x in np.asarray(cols[k]).tolist()] for k in META_COLUMNS
            if k in cols}
    t = np.asarray(table["t"], float)
    if len(t) > 1:                                   # what the driver would have heard
        write_wav(out / "run_hmi.wav", table, float(t[1] - t[0]))
    (out / "run.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return npz, csv_path


def _meta(cols: dict[str, np.ndarray], name: str, default: object = "") -> str:
    """First value of a 1-row metadata column, or `default` when the column is absent."""
    values = np.asarray(cols.get(name, []))
    return str(values[0]) if values.size else str(default)


def summary(cols: dict[str, np.ndarray]) -> str:
    """One line: max/mean |e_y|, max |a_y|, final state, and a warning when the run ended early."""
    e_y = np.abs(np.asarray(cols.get("e_y", []), dtype=float))
    if e_y.size == 0:
        return "CARLA run: no ticks logged"
    a_y = np.abs(np.asarray(cols.get("a_y", []), dtype=float))
    a_y_txt = f"max|a_y|={a_y.max():.2f} m/s^2 " if a_y.size else ""
    states = np.asarray(cols.get("state", []))
    final = str(states[-1]) if states.size else "?"
    end = _meta(cols, "end_reason", "time")
    expected = int(float(_meta(cols, "expected_ticks", e_y.size)))
    warn = "" if (end == "time" and e_y.size >= expected) else (
        f" WARNING: ended early ({end}, {e_y.size}/{expected} ticks)")
    return (f"CARLA run: n={e_y.size} max|e_y|={e_y.max():.3f} m "
            f"mean|e_y|={e_y.mean():.3f} m {a_y_txt}final state={final}{warn} "
            f"[SIM-CARLA, not validated]{_light_cam_text(cols)}")


def _light_cam_text(cols: dict[str, np.ndarray]) -> str:
    """Camera light colour against the simulator state (--lights with --camera), else nothing."""
    if "cam_sig_color" not in cols:
        return ""
    sim = np.asarray(cols.get("sig_color", []), dtype=object).astype(str)
    cam = np.asarray(cols["cam_sig_color"], dtype=object).astype(str)
    n = min(sim.size, cam.size)
    known = np.isin(sim[:n], ("RED", "YELLOW", "GREEN"))
    seen = known & (cam[:n] != "UNKNOWN") & (cam[:n] != "")
    unknown = int(np.sum(known & (cam[:n] == "UNKNOWN")))
    errors = int(float(_meta(cols, "cam_light_errors", 0)))
    same = float(np.mean(sim[:n][seen] == cam[:n][seen])) if seen.any() else math.nan
    agree = "no agreement" if math.isnan(same) else f"agree {100.0 * same:.0f}%"
    return (f"\n  light cam: {agree}, {int(seen.sum())} ticks compared, {unknown} UNKNOWN, "
            f"{errors} errors")


def loc_report(cols: dict[str, np.ndarray]) -> str:
    """loc_mode="est": station NEES against its chi2 band, s-error RMS and the map-trust
    fraction. GT-mode runs have no EKF and say so."""
    var = np.asarray(cols.get("loc_var_s", []), dtype=float)
    s_true = np.asarray(cols.get("s", []), dtype=float)
    if "so_gt_s" in cols:        # config R: the station is the sensor EKF's, the truth is only logged
        err = np.asarray(cols["so_est_s"], float) - np.asarray(cols["so_gt_s"], float)
        return (f"loc: sensor EKF (GNSS+IMU+wheel+lane camera, HD map); station error "
                f"RMS {float(np.sqrt(np.mean(err ** 2))):.2f} m, max {float(np.abs(err).max()):.2f} m")
    if s_true.size == 0 or not np.any(var > 0.0):
        return "loc: ground truth at the true station (loc_mode=gt, no EKF)"
    m = var > 0.0
    ds = np.asarray(cols["s_est"], dtype=float)[m] - s_true[m]
    n = int(ds.size)
    lo, hi = nees_band(n)
    nees = float(np.mean(ds ** 2 / var[m]))
    trust = np.asarray(cols.get("loc_trust", []), dtype=float)
    return (f"loc est: station NEES={nees:.2f} (chi2 band {lo:.2f}-{hi:.2f}, n={n}), "
            f"rms|s_err|={float(np.sqrt(np.mean(ds ** 2))):.2f} m, "
            f"map trusted on {100.0 * float(np.mean(trust.astype(bool))):.0f}% of ticks")


def cam_report(cols: dict[str, np.ndarray]) -> str:
    """--camera runs: availability and error of the camera lane against the truth columns."""
    if "cam_ok" not in cols:
        return "camera: off"
    ok = np.asarray(cols["cam_ok"], float) > 0.0
    if not ok.any():
        return "camera: no lane detected in any image"
    errs = [f"{name} rms {np.sqrt(np.mean(d ** 2)):.4f} max {np.abs(d).max():.4f}"
            for name, cam, true in (("e_y", "cam_ey", "e_y"), ("e_psi", "cam_epsi", "e_psi"),
                                    ("kappa", "cam_kappa", "kappa"))
            for d in [(np.asarray(cols[cam], float) - np.asarray(cols[true], float))[ok]]]
    return (f"camera: lane on {100.0 * ok.mean():.1f}% of ticks, error {', '.join(errs)}, "
            f"{np.median(np.asarray(cols['cam_ms'], float)):.0f} ms median")


def run_log_from_columns(cols: dict[str, np.ndarray], scenario: str = "carla_closed_loop",
                         seed: int = 0, dt: float = DT_DEFAULT) -> RunLog:
    """Columns -> adas.sim.runner.RunLog so metrics and the shared recorder can read them.

    Every logged column is copied (no column is invented); `collided`/`truncated` come from the
    run's own flags. META_COLUMNS are run-level, not per-tick, and are skipped.
    """
    run_log = RunLog(scenario, seed, dt)
    for name, values in cols.items():
        if name not in META_COLUMNS:
            run_log.rows[name] = list(values)
    run_log.collided = bool(np.any(np.asarray(cols.get("collided", [False]), dtype=bool)))
    run_log.truncated = _meta(cols, "end_reason", "time") != "time"
    return run_log


def _run_config(cfg: StackConfig) -> RunConfig:
    """StackConfig -> RunConfig (the metrics signature wants the runner's config type)."""
    return RunConfig(**{f.name: getattr(cfg, f.name) for f in fields(StackConfig)})


def evaluate(cols: dict[str, np.ndarray], sc: Scenario,
             cfg: StackConfig = StackConfig()) -> list[Check]:
    """adas.sim.metrics over a CARLA run. A missing per-tick column makes the evaluation
    not_applicable - the bridge never fabricates a column to make a check run."""
    run_log = run_log_from_columns(cols)
    missing = [name for name in METRIC_COLUMNS if name not in run_log.rows]
    if missing:
        return [Check("metrics", True, f"not evaluated: missing columns {missing}",
                      not_applicable=True)]
    return evaluate_run(run_log, sc, _run_config(cfg))


def write_rerun(cols: dict[str, np.ndarray], path: Path, out_file: str | FsPath) -> FsPath:
    """Write a .rrd of the run with the project recorder (ego vs path, e_y, delta, v)."""
    from adas.viz.rerun_export import export_rerun  # heavy import only when needed
    return export_rerun(run_log_from_columns(cols), path, out_file)


def _default_out_dir() -> FsPath:
    return FsPath(DEFAULT_OUT_ROOT) / time.strftime("%Y%m%d-%H%M%S")


def add_stack_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--j-kappa-cap", type=float, default=None, metavar="V",
                        help="curvature-change speed cap [m/s^3] (off by default; 2.5 proposed)")
    parser.add_argument("--vru-caution", action="store_true",
                        help="cap speed near narrow road users at the lane edge")
    parser.add_argument("--caution-after-cap", action="store_true",
                        help="VRU caution feed-forward judged after the lattice cap (fixes the "
                             "standstill deadlock)")
    parser.add_argument("--acc-auto-resume", action="store_true",
                        help="ACC leaves STOP_GO by itself once the lead has moved away "
                             "(no driver resume input exists in the sim)")
    parser.add_argument("--safe-stop-recover", type=float, default=0.0, metavar="S",
                        help="auto-reset SAFE_STOP -> STANDBY after S s of continuous health "
                             "(off by default; 3.0 proposed)")
    parser.add_argument("--lane-kappa-max", type=float, default=None, metavar="K",
                        help="M3 lane plausibility |kappa| bound [1/m] (default 0.1; Town01 has "
                             "real 0.15 corners that the default rejects as implausible)")
    parser.add_argument("--prediction", action="store_true",
                        help="lattice collision check uses multi-modal predicted obstacles "
                             "(IDM lane following / CTRV / CV pedestrians), not constant velocity")
    parser.add_argument("--pjso", action="store_true",
                        help="piecewise-jerk QPs (OSQP) smooth the lattice speed / lateral references")
    parser.add_argument("--legal-speed-cap", action="store_true",
                        help="hard speed cap from RulesConfig.v_legal_max (use with --signs)")
    parser.add_argument("--behavior", action="store_true",
                        help="tactical planner: overtake / lane change (needs truth lane-change "
                             "permission; not supported with --sensor-only)")
    parser.add_argument("--sensor-only", action="store_true",
                        help="config R: no simulator truth in the loop (GNSS+IMU+wheel EKF, lane "
                             "camera, LiDAR+radar objects, camera traffic lights, HD-map path)")
    parser.add_argument("--so-opt", action="append", default=[], metavar="NAME",
                        help="config R opt-in (repeatable): gnss-bias | ...; see sensor_only.SO_OPTS")
    parser.add_argument("--lattice", action="store_true",
                        help="Frenet lattice planner: speed cap + evasive lateral offset")
    parser.add_argument("--perception-health", action="store_true",
                        help="perception health monitors feed the degrade / MRM path")


def with_stack_flags(stack: StackConfig, j_kappa_cap: float | None,
                     vru_caution: bool, lattice: bool = False,
                     perception_health: bool = False, caution_after_cap: bool = False,
                     safe_stop_recover: float = 0.0,
                     acc_auto_resume: bool = False) -> StackConfig:
    """Apply the opt-in stack flags (off = the config unchanged)."""
    if caution_after_cap:
        stack = replace(stack, caution_after_cap=True)
    if acc_auto_resume:
        stack = replace(stack, acc=replace(stack.acc, auto_resume=True))
    if safe_stop_recover > 0.0:
        stack = replace(stack, supervisor=replace(stack.supervisor,
                                                  t_safe_stop_recover=safe_stop_recover))
    if lattice:
        stack = replace(stack, lattice_enabled=True)
    if perception_health:
        stack = replace(stack, health_enabled=True)
    if j_kappa_cap is not None:
        stack = replace(stack, speed_planner=replace(stack.speed_planner, j_kappa_cap=j_kappa_cap))
    return replace(stack, vru_caution=True) if vru_caution else stack


def with_extra_flags(stack: StackConfig, args: argparse.Namespace) -> StackConfig:
    """Opt-in stack flags added after with_stack_flags (getattr: missing = off)."""
    k = getattr(args, "lane_kappa_max", None)
    if k is not None:
        stack = replace(stack, monitors=replace(stack.monitors, kappa_max=k))
    if getattr(args, "prediction", False):
        stack = replace(stack, prediction=True)
    if getattr(args, "pjso", False):
        stack = replace(stack, pjso=True)
    if getattr(args, "legal_speed_cap", False):
        stack = replace(stack, legal_speed_cap=True)
    if getattr(args, "behavior", False):
        stack = replace(stack, behavior_enabled=True)
    return stack


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m adas.carla_bridge.run_carla",
                                     description="Closed-loop full-adas-stack run on CARLA.")
    parser.add_argument("--map", default="Town04_Opt")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--v-set", type=float, default=13.9, help="[m/s]")
    parser.add_argument("--spawn-index", type=int, default=0,
                        help="exact map spawn point (no fallback)")
    parser.add_argument("--e-y0", type=float, default=0.0,
                        help="[m] initial lateral offset, > 0 = right of the lane centre")
    parser.add_argument("--npc", type=int, default=0,
                        help="NPC vehicles ahead (traffic manager autopilot)")
    parser.add_argument("--loc", choices=LOC_MODES, default="gt",
                        help="localization: gt = truth station, est = Frenet EKF + M9")
    parser.add_argument("--lead-brake", type=float, default=None, metavar="T",
                        help="[s] the closest lead NPC brakes at full pedal from t = T")
    parser.add_argument("--vru", choices=VRU_KINDS, default="none",
                        help="one VRU crosses the ego lane: none | pedestrian | cyclist")
    parser.add_argument("--vru-ttc", type=float, default=VRU_TTC_DEFAULT, metavar="T",
                        help="[s] the VRU reaches the lane centre when the ego gets there "
                             f"after T (PROPOSED, default {VRU_TTC_DEFAULT:.1f} s)")
    parser.add_argument("--vru-t-vis", type=float, default=0.0, metavar="T",
                        help="[s] visible-crossing lead time: the VRU starts u*T from the lane "
                             "centre and moving T seconds before the ego arrives (0 = the "
                             "sudden-emergence geometry at the lane edge + 1.5 m)")
    parser.add_argument("--seed", type=int, default=0, help="sensor noise and traffic manager")
    parser.add_argument("--weather", default=None, help="carla.WeatherParameters preset name")
    parser.add_argument("--signs", action="store_true", help="feed map speed limits to TSR")
    parser.add_argument("--lights", action="store_true",
                        help="stop at red/yellow traffic lights (simulator truth, PROPOSED)")
    parser.add_argument("--camera", choices=CAMERA_MODES, default="off",
                        help="lane from the ego camera: shadow = log only, control = steer with it "
                             "(needs --loc est)")
    parser.add_argument("--rerun", nargs="?", const=True, default=None, metavar="FILE.RRD",
                        help="write a Rerun recording (default <out>/run.rrd)")
    parser.add_argument("--live", default=None, metavar="HOST[:PORT]",
                        help="stream camera overlay, LiDAR and values to the ROS node (port 5600)")
    parser.add_argument("--twin", action="store_true",
                        help="enable opt-in digital twin (CAN-FD + AI + Safety Shield)")
    parser.add_argument("--ai-backend", default="auto",
                        help="AI perception backend: auto | onnx | ultralytics | stub")
    parser.add_argument("--ai-model", default="", help="path to AI perception model weights")
    parser.add_argument("--can-drop-every", type=int, default=0,
                        help="inject CAN-FD frame drop every N ticks (0 = off)")
    parser.add_argument("--object-source", choices=OBJECT_SOURCES, default="truth",
                        help="objects for the stack: truth, or ai = tracked detections (needs "
                             "--twin --camera shadow --ai-model)")
    parser.add_argument("--cam-drop-every", type=int, default=0,
                        help="inject a 0.5 s AI camera outage every N ticks (0 = off)")
    parser.add_argument("--path-length", type=float, default=0.0, metavar="M",
                        help="[m] reference path length (0 = v_set * seconds + 150)")
    parser.add_argument("--imm-tracker", action="store_true",
                        help="twin hook: IMM tracker instead of the legacy one (needs --twin)")
    add_stack_flags(parser)
    parser.add_argument("--out", default=None)
    parser.add_argument("--host", default=os.environ.get("CARLA_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=2000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = replace(LoopConfig(), v_set=args.v_set, seconds=args.seconds,
                  spawn_index=args.spawn_index, e_y0=args.e_y0, npc=args.npc, loc=args.loc,
                  lead_brake_t=args.lead_brake, vru=args.vru, vru_ttc=args.vru_ttc,
                  vru_t_vis=args.vru_t_vis, seed=args.seed, weather=args.weather,
                  signs=args.signs, lights=args.lights, camera=args.camera,
                  twin=args.twin, ai_backend=args.ai_backend, ai_model=args.ai_model,
                  can_drop_every=args.can_drop_every, imm_tracker=args.imm_tracker,
                  object_source=args.object_source, cam_drop_every=args.cam_drop_every,
                  path_length=args.path_length, sensor_only=args.sensor_only,
                  so_opts=tuple(args.so_opt),
                  stack=with_extra_flags(
                      with_stack_flags(StackConfig(), args.j_kappa_cap, args.vru_caution,
                                       args.lattice, args.perception_health,
                                       args.caution_after_cap, args.safe_stop_recover,
                                       args.acc_auto_resume), args))
    out = FsPath(args.out) if args.out else _default_out_dir()
    rrd = None if args.rerun is None else (out / "run.rrd" if args.rerun is True
                                           else FsPath(args.rerun))
    cols = run(host=args.host, port=args.port, map_name=args.map, cfg=cfg, rerun=rrd,
               live=args.live)
    npz, csv_path = write_run(cols, out)
    text = (f"{summary(cols)}\n{loc_report(cols)}\n{cam_report(cols)}\n"
            f"route={_meta(cols, 'route')} npc={_meta(cols, 'npc_spawned')} "
            f"steer={_meta(cols, 'steer_source')}\n"
            f"wrote {npz} and {csv_path}\n")
    if rrd is not None:
        text += f"wrote {rrd}\n"
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
