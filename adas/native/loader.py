"""Strangler-pattern opt-in loader and ctypes wrappers for `libadas_native.so`.

Implements the migration switch specified in `docs/design/CPP_RUST_MIGRATION.md` §2.5:
- Default implementation is `"python"` (`DEFAULT_IMPL = "python"`).
- Callers opt in to C++20 native compute via `select_impl(module, impl="native")`.
- Wrappers preserve exact Python dataclass contracts (`RssParams`, `RssObject`,
  `RssResult`, `SpeedCtlConfig`, `SpeedCtlMemory`, `VehicleParams`, `ActuatorCmd`,
  `LongitudinalCmd`) with zero third-party binding dependencies.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from adas.control import longitudinal as py_longitudinal
from adas.control.longitudinal import SpeedCtlConfig, SpeedCtlMemory
from adas.core.types import ActuatorCmd, LongitudinalCmd, LonSource, VehicleParams
from adas.safety import rss as py_rss
from adas.safety.rss import RssObject, RssParams, RssResult

ImplKind = Literal["python", "native"]
ModuleKind = Literal["rss", "longitudinal"]

DEFAULT_IMPL: ImplKind = "python"

# AdasStatus enum values from cpp/adas_bindings/include/adas/bindings/c_api.h
ADAS_OK = 0
ADAS_ERR_NULL_PTR = -1
ADAS_ERR_NON_FINITE = -2
ADAS_ERR_INVALID_ARG = -3

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NATIVE_LIB_PATH = _REPO_ROOT / "build" / "cpp" / "adas_bindings" / "libadas_native.so"

_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


# ---------------------------------------------------------------------------
# C ABI struct mirrors (exact field order & types from c_api.h)
# ---------------------------------------------------------------------------


class AdasRssParams(ctypes.Structure):
    _fields_ = [
        ("rho", ctypes.c_double),
        ("a_max_lon", ctypes.c_double),
        ("b_min_lon", ctypes.c_double),
        ("b_max_lon", ctypes.c_double),
        ("a_max_lat", ctypes.c_double),
        ("b_min_lat", ctypes.c_double),
        ("mu", ctypes.c_double),
        ("lat_overlap_m", ctypes.c_double),
        ("ttc_min_ignore", ctypes.c_double),
    ]


class AdasRssObject(ctypes.Structure):
    _fields_ = [
        ("s_rear", ctypes.c_double),
        ("l", ctypes.c_double),
        ("v", ctypes.c_double),
        ("length", ctypes.c_double),
        ("width", ctypes.c_double),
        ("v_l", ctypes.c_double),
    ]


class AdasRssResult(ctypes.Structure):
    _fields_ = [
        ("gap", ctypes.c_double),
        ("d_min", ctypes.c_double),
        ("out_delta", ctypes.c_double),
        ("out_accel", ctypes.c_double),
        ("lon_unsafe", ctypes.c_int32),
        ("lat_unsafe_right", ctypes.c_int32),
        ("lat_unsafe_left", ctypes.c_int32),
        ("_reserved", ctypes.c_int32),
    ]


class AdasSpeedCtlConfig(ctypes.Structure):
    _fields_ = [
        ("kp", ctypes.c_double),
        ("ki", ctypes.c_double),
        ("i_max", ctypes.c_double),
        ("a_min", ctypes.c_double),
        ("a_max", ctypes.c_double),
        ("use_resistance_ff", ctypes.c_int32),
        ("_reserved", ctypes.c_int32),
    ]


class AdasVehicleResistance(ctypes.Structure):
    _fields_ = [
        ("drag_coeff", ctypes.c_double),
        ("rolling_accel", ctypes.c_double),
    ]


class AdasSpeedStepOutput(ctypes.Structure):
    _fields_ = [
        ("accel", ctypes.c_double),
        ("next_integral", ctypes.c_double),
    ]


# ---------------------------------------------------------------------------
# Library loading & ABI signature registration
# ---------------------------------------------------------------------------


def _resolve_lib_path(lib_path: str | Path | None = None) -> Path:
    if lib_path is not None:
        return Path(lib_path).resolve()
    env_override = os.environ.get("ADAS_NATIVE_LIB_PATH")
    if env_override:
        return Path(env_override).resolve()
    return DEFAULT_NATIVE_LIB_PATH.resolve()


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.adas_native_version.argtypes = []
    lib.adas_native_version.restype = ctypes.c_char_p

    lib.adas_core_wrap_angle.argtypes = [ctypes.c_double]
    lib.adas_core_wrap_angle.restype = ctypes.c_double

    lib.adas_core_clamp.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.adas_core_clamp.restype = ctypes.c_int32

    lib.adas_rss_default_params.argtypes = [ctypes.POINTER(AdasRssParams)]
    lib.adas_rss_default_params.restype = None

    lib.adas_rss_d_lon_min.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(AdasRssParams),
    ]
    lib.adas_rss_d_lon_min.restype = ctypes.c_double

    lib.adas_rss_d_lat_min.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(AdasRssParams),
    ]
    lib.adas_rss_d_lat_min.restype = ctypes.c_double

    lib.adas_rss_proper_response.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(AdasRssObject),
        ctypes.c_size_t,
        ctypes.POINTER(AdasRssParams),
        ctypes.POINTER(AdasRssResult),
    ]
    lib.adas_rss_proper_response.restype = ctypes.c_int32

    lib.adas_lon_default_config.argtypes = [ctypes.POINTER(AdasSpeedCtlConfig)]
    lib.adas_lon_default_config.restype = None

    lib.adas_lon_default_vehicle_resistance.argtypes = [ctypes.POINTER(AdasVehicleResistance)]
    lib.adas_lon_default_vehicle_resistance.restype = None

    lib.adas_lon_resistance_ff.argtypes = [
        ctypes.c_double,
        ctypes.POINTER(AdasVehicleResistance),
    ]
    lib.adas_lon_resistance_ff.restype = ctypes.c_double

    lib.adas_lon_kinematic_to_command.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(AdasVehicleResistance),
    ]
    lib.adas_lon_kinematic_to_command.restype = ctypes.c_double

    lib.adas_lon_speed_step.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(AdasVehicleResistance),
        ctypes.POINTER(AdasSpeedCtlConfig),
        ctypes.POINTER(AdasSpeedStepOutput),
    ]
    lib.adas_lon_speed_step.restype = ctypes.c_int32


def load_native_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Load `libadas_native.so`, configure ctypes signatures, and cache by resolved path."""
    resolved = _resolve_lib_path(lib_path)
    cached = _LIB_CACHE.get(resolved)
    if cached is not None:
        return cached
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Native library not found at {resolved}. "
            "Build it with: cmake --preset default && cmake --build --preset default"
        )
    lib = ctypes.CDLL(str(resolved))
    _configure_signatures(lib)
    _LIB_CACHE[resolved] = lib
    return lib


def is_native_available(lib_path: str | Path | None = None) -> bool:
    """Return True iff `libadas_native.so` exists and loads cleanly."""
    try:
        load_native_lib(lib_path)
        return True
    except (FileNotFoundError, OSError):
        return False


def native_version(lib_path: str | Path | None = None) -> str:
    """Return the native shared library version string."""
    lib = load_native_lib(lib_path)
    raw = lib.adas_native_version()
    return raw.decode("utf-8") if raw is not None else ""


# ---------------------------------------------------------------------------
# Status translation & marshaling helpers
# ---------------------------------------------------------------------------


def _check_status(status: int, fn_name: str) -> None:
    if status == ADAS_OK:
        return
    if status == ADAS_ERR_NON_FINITE:
        raise ValueError(f"{fn_name}: non-finite input")
    if status == ADAS_ERR_INVALID_ARG:
        raise ValueError(f"{fn_name}: invalid argument")
    if status == ADAS_ERR_NULL_PTR:
        raise RuntimeError(f"{fn_name}: unexpected NULL pointer in native C API")
    raise RuntimeError(f"{fn_name}: native C API returned error status {status}")


def _to_c_rss_params(p: RssParams) -> AdasRssParams:
    return AdasRssParams(
        rho=p.rho,
        a_max_lon=p.a_max_lon,
        b_min_lon=p.b_min_lon,
        b_max_lon=p.b_max_lon,
        a_max_lat=p.a_max_lat,
        b_min_lat=p.b_min_lat,
        mu=p.mu,
        lat_overlap_m=p.lat_overlap_m,
        ttc_min_ignore=p.ttc_min_ignore,
    )


def _to_c_speed_cfg(cfg: SpeedCtlConfig) -> AdasSpeedCtlConfig:
    return AdasSpeedCtlConfig(
        kp=cfg.kp,
        ki=cfg.ki,
        i_max=cfg.i_max,
        a_min=cfg.a_min,
        a_max=cfg.a_max,
        use_resistance_ff=1 if cfg.use_resistance_ff else 0,
        _reserved=0,
    )


def _to_c_veh_resistance(p: VehicleParams) -> AdasVehicleResistance:
    return AdasVehicleResistance(
        drag_coeff=p.drag_coeff,
        rolling_accel=p.rolling_accel,
    )


# ---------------------------------------------------------------------------
# Core math native wrappers
# ---------------------------------------------------------------------------


def native_wrap_angle(angle_rad: float) -> float:
    """Wrap angle [rad] into [-pi, pi) via `adas_core_wrap_angle`."""
    lib = load_native_lib()
    return float(lib.adas_core_wrap_angle(angle_rad))


def native_clamp(x: float, lo: float, hi: float) -> float:
    """Clamp x into [lo, hi] via `adas_core_clamp`."""
    lib = load_native_lib()
    out = ctypes.c_double(0.0)
    status = lib.adas_core_clamp(x, lo, hi, ctypes.byref(out))
    _check_status(status, "clamp")
    return float(out.value)


# ---------------------------------------------------------------------------
# RSS native wrappers (matching adas.safety.rss)
# ---------------------------------------------------------------------------


def native_d_lon_min(v_rear: float, v_front: float, p: RssParams = RssParams()) -> float:
    """Minimum safe longitudinal gap [m] via `adas_rss_d_lon_min`."""
    lib = load_native_lib()
    c_params = _to_c_rss_params(p)
    return float(lib.adas_rss_d_lon_min(v_rear, v_front, ctypes.byref(c_params)))


def native_d_lat_min(v1: float, v2: float, p: RssParams = RssParams()) -> float:
    """Minimum safe lateral gap [m] via `adas_rss_d_lat_min`."""
    lib = load_native_lib()
    c_params = _to_c_rss_params(p)
    return float(lib.adas_rss_d_lat_min(v1, v2, ctypes.byref(c_params)))


def native_proper_response(
    cmd: ActuatorCmd,
    s_front: float,
    ego_l: float,
    ego_w: float,
    v: float,
    objs: Iterable[RssObject],
    p: RssParams = RssParams(),
    v_l_ego: float = 0.0,
) -> RssResult:
    """Apply RSS proper response via `adas_rss_proper_response`."""
    lib = load_native_lib()
    obj_list = list(objs)
    n_objs = len(obj_list)
    if n_objs > 0:
        arr_type = AdasRssObject * n_objs
        c_objs = arr_type(
            *(
                AdasRssObject(
                    s_rear=o.s_rear,
                    l=o.l,
                    v=o.v,
                    length=o.length,
                    width=o.width,
                    v_l=o.v_l,
                )
                for o in obj_list
            )
        )
        objs_ptr = ctypes.cast(c_objs, ctypes.POINTER(AdasRssObject))
    else:
        objs_ptr = ctypes.POINTER(AdasRssObject)()

    c_params = _to_c_rss_params(p)
    c_result = AdasRssResult()
    status = lib.adas_rss_proper_response(
        cmd.delta,
        cmd.accel,
        s_front,
        ego_l,
        ego_w,
        v,
        v_l_ego,
        objs_ptr,
        n_objs,
        ctypes.byref(c_params),
        ctypes.byref(c_result),
    )
    _check_status(status, "proper_response")

    out_accel = float(c_result.out_accel)
    out_delta = float(c_result.out_delta)
    out_cmd = (
        cmd
        if (out_accel == cmd.accel and out_delta == cmd.delta)
        else replace(cmd, accel=out_accel, delta=out_delta)
    )
    return RssResult(
        lon_unsafe=bool(c_result.lon_unsafe),
        lat_unsafe_right=bool(c_result.lat_unsafe_right),
        lat_unsafe_left=bool(c_result.lat_unsafe_left),
        gap=float(c_result.gap),
        d_min=float(c_result.d_min),
        cmd=out_cmd,
    )


class NativeRss:
    """Drop-in native namespace matching `adas.safety.rss`."""

    impl: ImplKind = "native"
    RssParams = RssParams
    RssObject = RssObject
    RssResult = RssResult
    d_lon_min = staticmethod(native_d_lon_min)
    d_lat_min = staticmethod(native_d_lat_min)
    proper_response = staticmethod(native_proper_response)


# ---------------------------------------------------------------------------
# Longitudinal controller native wrappers (matching adas.control.longitudinal)
# ---------------------------------------------------------------------------


def native_resistance_ff(v: float, p: VehicleParams) -> float:
    """Drag + rolling resistance feed-forward [m/s^2] via `adas_lon_resistance_ff`."""
    lib = load_native_lib()
    c_veh = _to_c_veh_resistance(p)
    return float(lib.adas_lon_resistance_ff(v, ctypes.byref(c_veh)))


def native_kinematic_to_command(a_kin: float, v: float, p: VehicleParams) -> float:
    """Convert kinematic acceleration demand to actuator command via `adas_lon_kinematic_to_command`."""
    lib = load_native_lib()
    c_veh = _to_c_veh_resistance(p)
    return float(lib.adas_lon_kinematic_to_command(a_kin, v, ctypes.byref(c_veh)))


def native_speed_step(
    v_ref: float,
    a_ref: float,
    v: float,
    dt: float,
    mem: SpeedCtlMemory,
    p: VehicleParams,
    cfg: SpeedCtlConfig,
) -> tuple[LongitudinalCmd, SpeedCtlMemory]:
    """Compute one FF + PI speed controller tick via `adas_lon_speed_step`."""
    lib = load_native_lib()
    c_veh = _to_c_veh_resistance(p)
    c_cfg = _to_c_speed_cfg(cfg)
    c_out = AdasSpeedStepOutput()
    status = lib.adas_lon_speed_step(
        v_ref,
        a_ref,
        v,
        dt,
        mem.integral,
        ctypes.byref(c_veh),
        ctypes.byref(c_cfg),
        ctypes.byref(c_out),
    )
    _check_status(status, "speed_step")
    return (
        LongitudinalCmd(float(c_out.accel), LonSource.SPEED),
        SpeedCtlMemory(float(c_out.next_integral)),
    )


class NativeLongitudinal:
    """Drop-in native namespace matching `adas.control.longitudinal`."""

    impl: ImplKind = "native"
    SpeedCtlConfig = SpeedCtlConfig
    SpeedCtlMemory = SpeedCtlMemory
    resistance_ff = staticmethod(native_resistance_ff)
    kinematic_to_command = staticmethod(native_kinematic_to_command)
    speed_step = staticmethod(native_speed_step)


# ---------------------------------------------------------------------------
# Strangler-pattern module selector (§2.5)
# ---------------------------------------------------------------------------

_PYTHON_IMPLS: dict[ModuleKind, Any] = {
    "rss": py_rss,
    "longitudinal": py_longitudinal,
}

_NATIVE_IMPLS: dict[ModuleKind, Any] = {
    "rss": NativeRss,
    "longitudinal": NativeLongitudinal,
}


def select_impl(
    module: ModuleKind,
    impl: ImplKind = DEFAULT_IMPL,
    *,
    fallback: bool = False,
) -> Any:
    """Select the Python reference or C++20 native implementation for a migrated module.

    Args:
        module: Target migrated module name (`"rss"` or `"longitudinal"`).
        impl: Implementation selector (`"python"` default, or `"native"` opt-in).
        fallback: If True and `impl="native"` cannot load `libadas_native.so`,
            fall back to the Python implementation instead of raising.

    Returns:
        Module or namespace object exposing the target module's public API.
    """
    if module not in _PYTHON_IMPLS:
        raise ValueError(
            f"Unknown migrated module {module!r}; expected one of {sorted(_PYTHON_IMPLS)}"
        )
    if impl not in ("python", "native"):
        raise ValueError(f"Unknown impl {impl!r}; expected 'python' or 'native'")
    if impl == "python":
        return _PYTHON_IMPLS[module]

    try:
        load_native_lib()
    except (FileNotFoundError, OSError):
        if fallback:
            return _PYTHON_IMPLS[module]
        raise
    return _NATIVE_IMPLS[module]
