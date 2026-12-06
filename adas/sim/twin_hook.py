"""Digital Twin end-to-end hook: CAN-FD ECU -> AI Tracker -> Safety Shield -> Telemetry."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

from adas.canbus import (
    AdasCmdFrame,
    CanBusState,
    CanFaultConfig,
    bus_step,
    can_diag_dict,
)
from adas.perception.ai_detector import AIDetectorConfig, ObjClass, PerceivedObj3D
from adas.perception.imm import ImmState, confirmed_tracks, imm_step
from adas.perception.tracker import TrackerState, tracker_step
from adas.safety.shield import (
    ShieldConfig,
    ShieldInput,
    shadow_compare,
    shield_step,
)


@dataclass(frozen=True, slots=True)
class TwinConfig:
    """Configuration for optional Digital Twin step hook."""
    enabled: bool = False
    can_fault: CanFaultConfig = CanFaultConfig()
    ai_cfg: AIDetectorConfig = AIDetectorConfig()
    shield_cfg: ShieldConfig = ShieldConfig()
    match_radius_m: float = 3.5   # PROPOSED: shadow-compare match radius
    tracker: str = "legacy"       # "legacy" | "imm"


@dataclass(frozen=True, slots=True)
class TwinState:
    """Immutable Digital Twin state across ticks."""
    can: CanBusState
    tracker: TrackerState
    tick: int = 0
    imm: ImmState | None = None


def twin_init(cfg: TwinConfig = TwinConfig()) -> TwinState:
    """Create initial Digital Twin state."""
    del cfg
    return TwinState(can=CanBusState(), tracker=TrackerState(), tick=0)


def _safe_num(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def _build_payload(
    *,
    sh_delta: float,
    sh_accel: float,
    sh_intervened: bool,
    sh_mrm: bool,
    sh_reason: str,
    can_state: CanBusState,
    tracker_state: TrackerState,
    ai_objs: Sequence[PerceivedObj3D],
    ai_latency_ms: float,
    truth_xy: Sequence[tuple[float, float]],
    active_backend: str,
    cfg: TwinConfig,
    ai_enabled: bool,
    to_path: Callable[[float, float], tuple[float, float]] | None = None,
    require_map: bool = False,
) -> dict[str, Any]:
    tracks = [tr for tr in tracker_state.tracks if tr.cls != ObjClass.TRAFFIC_LIGHT]
    ai_off = not ai_enabled
    if ai_off or (require_map and to_path is None and tracks):
        shadow = None        # never compare across frames (world AI vs Frenet truth)
    else:
        ai_xy = [to_path(tr.x, tr.y) if to_path else (tr.x, tr.y) for tr in tracks]
        shadow = shadow_compare(truth_xy, ai_xy, cfg.match_radius_m)
    # counts follow the tracks the 3D view draws; raw ai_objs is empty on frames the detector skips
    vru_count = sum(1 for tr in tracks if tr.cls in (ObjClass.PEDESTRIAN, ObjClass.CYCLIST))
    light_color = next(
        (o.light_color for o in ai_objs if o.cls == ObjClass.TRAFFIC_LIGHT and o.light_color),
        "",
    )
    return {
        "delta_cmd": float(sh_delta),
        "a_cmd": float(sh_accel),
        "can": can_diag_dict(can_state),
        "shield": {
            "intervened": sh_intervened,
            "mrm_required": sh_mrm,
            "reason": sh_reason,
        },
        "ai_perception": {"backend": "off"} if ai_off else {
            "backend": active_backend or "stub",
            "latency_ms": _safe_num(ai_latency_ms),
            "objects_count": len(tracks),
            "vru_count": vru_count,
            "light_color": light_color,
            **({} if shadow is None else {"shadow": {
                "precision": _safe_num(shadow.precision),
                "recall": _safe_num(shadow.recall),
                "pos_rmse_m": _safe_num(shadow.pos_rmse_m),
                "tp": shadow.tp,
                "fp": shadow.fp,
                "fn": shadow.fn,
            }}),
        },
        "ai_objects": [
            {
                "id": tr.track_id,
                "x": float(tr.x),
                "y": float(tr.y),
                "length": float(tr.length),
                "width": float(tr.width),
                "cls": tr.cls.value,
                **({"yaw_rate": float(tr.yaw_rate), "p_ctrv": float(tr.p_ctrv)}
                   if cfg.tracker == "imm" else {}),
            }
            for tr in tracks     # the light is drawn on /adas/traffic, not as a box
        ],
    }


def twin_step(
    state: TwinState,
    *,
    t: float,
    dt: float,
    delta_cmd: float,
    a_cmd: float,
    v: float,
    e_y: float,
    kappa: float,
    solid_left: bool = False,
    solid_right: bool = False,
    lead_gap: float = math.nan,
    lead_rel_v: float = 0.0,
    lead_is_vru: bool = False,
    truth_xy: Sequence[tuple[float, float]] = (),
    ai_objs: Sequence[PerceivedObj3D] = (),
    ai_latency_ms: float = 0.0,
    active_backend: str = "",
    cfg: TwinConfig = TwinConfig(),
    to_path: Callable[[float, float], tuple[float, float]] | None = None,
    require_map: bool = False,
    ai_enabled: bool | None = None,
) -> tuple[TwinState, dict[str, Any]]:
    """Run one pure Digital Twin tick: CAN-FD -> Tracker -> Shadow -> Safety Shield."""
    cmd_frame = AdasCmdFrame(
        delta_rad=delta_cmd,
        accel_mps2=a_cmd,
        aeb_active=False,
        state_code=0,
        alive_cnt=state.tick % 16,
    )
    can_state, _, _ = bus_step(state.can, cmd_frame, t, cfg.can_fault)
    imm_state = state.imm
    if cfg.tracker == "imm":
        imm_state = imm_step(state.imm or ImmState(), ai_objs, dt)
        tracker_state = TrackerState(confirmed_tracks(imm_state), imm_state.next_id)
    else:
        tracker_state = tracker_step(state.tracker, ai_objs, dt)
    sh_in = ShieldInput(
        delta_cmd=delta_cmd,
        a_cmd=a_cmd,
        v=v,
        e_y=e_y,
        kappa=kappa,
        solid_left=solid_left,
        solid_right=solid_right,
        lead_gap=lead_gap,
        lead_rel_v=lead_rel_v,
        lead_is_vru=lead_is_vru,
        can_healthy=can_state.healthy,
        perception_ok=True,
    )
    sh_out = shield_step(sh_in, cfg.shield_cfg)
    payload = _build_payload(
        sh_delta=sh_out.delta_cmd,
        sh_accel=sh_out.a_cmd,
        sh_intervened=sh_out.intervened,
        sh_mrm=sh_out.mrm_required,
        sh_reason=sh_out.reason,
        can_state=can_state,
        tracker_state=tracker_state,
        ai_objs=ai_objs,
        ai_latency_ms=ai_latency_ms,
        truth_xy=truth_xy,
        active_backend=active_backend,
        cfg=cfg,
        ai_enabled=bool(active_backend or cfg.ai_cfg.model_path or ai_objs)
        if ai_enabled is None else ai_enabled,
        to_path=to_path,
        require_map=require_map,
    )
    return TwinState(can=can_state, tracker=tracker_state, tick=state.tick + 1, imm=imm_state), payload


def twin_carla_init(
    ai_backend: str = "auto",
    ai_model: str = "",
    can_drop_every: int = 0,
) -> tuple[TwinConfig, TwinState]:
    """Build TwinConfig + initial TwinState for a CARLA closed-loop run."""
    cfg = TwinConfig(
        enabled=True,
        can_fault=CanFaultConfig(drop_every=can_drop_every),
        ai_cfg=AIDetectorConfig(backend=ai_backend, model_path=ai_model),
    )
    return cfg, twin_init(cfg)


def twin_carla_tick(
    state: TwinState,
    cfg: TwinConfig,
    obs: Any,
    out: Any,
    dt: float,
    ai_objs: Sequence[PerceivedObj3D] = (),
    ai_latency_ms: float = 0.0,
    active_backend: str = "",
    to_path: Callable[[float, float], tuple[float, float]] | None = None,
    lead_gap: float = math.nan,
    lead_rel_v: float = 0.0,
    lead_is_vru: bool = False,
    ai_enabled: bool | None = None,
) -> tuple[TwinState, dict[str, Any]]:
    """Run one twin_step from CARLA obs/out without mutating simulator truth."""
    # truth is the actor centre in Frenet, the same frame as to_path(AI track)
    truth_xy = tuple((float(a.s_rear + 0.5 * a.length), float(a.l)) for a in obs.actors)
    return twin_step(
        state,
        t=float(obs.t),
        dt=dt,
        delta_cmd=float(out.cmd.delta),
        a_cmd=float(out.cmd.accel),
        v=float(obs.v),
        e_y=float(obs.truth.rear.e_y),     # WorldObs keeps the lateral errors in truth.rear
        kappa=float(obs.truth.rear.kappa),
        solid_left=bool(obs.solid_left),
        solid_right=bool(obs.solid_right),
        lead_gap=lead_gap if math.isfinite(lead_gap) else math.nan,
        lead_rel_v=lead_rel_v,
        lead_is_vru=lead_is_vru,
        truth_xy=truth_xy,
        ai_objs=ai_objs,
        ai_latency_ms=ai_latency_ms,
        active_backend=active_backend,
        cfg=cfg,
        to_path=to_path,
        require_map=True,
        ai_enabled=ai_enabled,
    )
