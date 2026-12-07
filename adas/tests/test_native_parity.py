"""Parity and Strangler-switch tests for the C++20 native bridge (`adas.native`).

Verifies:
1. `libadas_native.so` loads cleanly via `adas.native` and exposes core math helpers.
2. C++20 vs Python RSS parity (`d_lon_min`, `d_lat_min`, `proper_response`) across >= 50
   randomized and edge-case inputs within `atol=1e-9, rtol=1e-7`.
3. C++20 vs Python Longitudinal controller parity (`resistance_ff`, `kinematic_to_command`,
   `speed_step`) across multi-tick step, ramp, standstill, and anti-windup sequences within
   `atol=1e-9, rtol=1e-7`.
4. Strangler switch (`impl="python"` default vs `impl="native"` opt-in and fallback).
5. All Phase-0 C++/Rust migration artifacts exist and parse cleanly.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path

import pytest
import yaml

from adas.control import longitudinal as py_longitudinal
from adas.control.longitudinal import SpeedCtlConfig, SpeedCtlMemory
from adas.core import mathutil as py_mathutil
from adas.core.types import ActuatorCmd, VehicleParams
from adas.native import (
    DEFAULT_IMPL,
    DEFAULT_NATIVE_LIB_PATH,
    NativeLongitudinal,
    NativeRss,
    is_native_available,
    load_native_lib,
    native_clamp,
    native_d_lat_min,
    native_d_lon_min,
    native_kinematic_to_command,
    native_proper_response,
    native_resistance_ff,
    native_speed_step,
    native_version,
    native_wrap_angle,
    select_impl,
)
from adas.safety import rss as py_rss
from adas.safety.rss import RssObject, RssParams

ATOL = 1e-9
RTOL = 1e-7
REPO_ROOT = Path(__file__).resolve().parents[2]


def _assert_close(actual: float, expected: float, *, label: str = "") -> None:
    if math.isinf(expected):
        assert math.isinf(actual) and (
            math.copysign(1.0, actual) == math.copysign(1.0, expected)
        ), f"{label}: expected {expected}, got {actual}"
        return
    assert math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL), (
        f"{label}: expected {expected!r}, got {actual!r} (abs_err={abs(actual - expected):.3e})"
    )


# ---------------------------------------------------------------------------
# 1. Native library loading & core math parity
# ---------------------------------------------------------------------------


def test_native_library_loads_cleanly() -> None:
    assert DEFAULT_NATIVE_LIB_PATH.is_file(), (
        f"Expected built native library at {DEFAULT_NATIVE_LIB_PATH}"
    )
    assert is_native_available() is True
    lib = load_native_lib()
    assert lib is load_native_lib(), "load_native_lib should cache the loaded CDLL handle"
    version = native_version()
    assert isinstance(version, str) and len(version) > 0


def test_core_math_parity() -> None:
    rng = random.Random(20261207)
    angles = [-10.0, -math.pi, -math.pi + 1e-12, 0.0, math.pi - 1e-12, math.pi, 10.0]
    angles.extend(rng.uniform(-50.0, 50.0) for _ in range(50))
    for angle in angles:
        _assert_close(native_wrap_angle(angle), py_mathutil.wrap_angle(angle), label="wrap_angle")

    for x, lo, hi in [(-5.0, -1.0, 1.0), (0.25, -1.0, 1.0), (5.0, -1.0, 1.0), (2.0, 2.0, 2.0)]:
        _assert_close(native_clamp(x, lo, hi), py_mathutil.clamp(x, lo, hi), label="clamp")

    with pytest.raises(ValueError):
        native_clamp(0.0, 2.0, 1.0)


# ---------------------------------------------------------------------------
# 2. C++20 vs Python RSS parity (>= 50 randomized & edge-case inputs)
# ---------------------------------------------------------------------------


def test_rss_d_lon_min_edge_and_randomized_parity() -> None:
    edge_cases = [
        (0.0, 0.0, RssParams()),
        (-5.0, 10.0, RssParams()),
        (10.0, -3.0, RssParams()),
        (15.0, 15.0, RssParams()),
        (30.0, 0.0, RssParams()),
        (5.0, 35.0, RssParams()),
        (22.0, 12.0, RssParams(rho=0.75, a_max_lon=3.0, b_min_lon=5.0, b_max_lon=9.5)),
    ]
    for idx, (v_rear, v_front, params) in enumerate(edge_cases):
        _assert_close(
            native_d_lon_min(v_rear, v_front, params),
            py_rss.d_lon_min(v_rear, v_front, params),
            label=f"d_lon_min edge[{idx}]",
        )

    rng = random.Random(101)
    for idx in range(60):
        params = RssParams(
            rho=rng.uniform(0.1, 1.2),
            a_max_lon=rng.uniform(0.5, 4.5),
            b_min_lon=rng.uniform(1.5, 6.0),
            b_max_lon=rng.uniform(4.0, 10.0),
        )
        v_rear = rng.uniform(-5.0, 45.0)
        v_front = rng.uniform(-5.0, 45.0)
        _assert_close(
            native_d_lon_min(v_rear, v_front, params),
            py_rss.d_lon_min(v_rear, v_front, params),
            label=f"d_lon_min rand[{idx}]",
        )


def test_rss_d_lat_min_edge_and_randomized_parity() -> None:
    edge_cases = [
        (0.0, 0.0, RssParams()),
        (-2.0, -2.0, RssParams()),
        (2.0, 2.0, RssParams()),
        (1.5, -1.5, RssParams()),
        (-0.2, 0.2, RssParams()),
        (3.0, 1.0, RssParams(rho=0.6, a_max_lat=0.8, b_min_lat=1.2, mu=0.45)),
    ]
    for idx, (v1, v2, params) in enumerate(edge_cases):
        _assert_close(
            native_d_lat_min(v1, v2, params),
            py_rss.d_lat_min(v1, v2, params),
            label=f"d_lat_min edge[{idx}]",
        )

    rng = random.Random(202)
    for idx in range(60):
        params = RssParams(
            rho=rng.uniform(0.1, 1.2),
            a_max_lat=rng.uniform(0.1, 2.0),
            b_min_lat=rng.uniform(0.3, 3.0),
            mu=rng.uniform(0.05, 1.0),
        )
        v1 = rng.uniform(-4.0, 4.0)
        v2 = rng.uniform(-4.0, 4.0)
        _assert_close(
            native_d_lat_min(v1, v2, params),
            py_rss.d_lat_min(v1, v2, params),
            label=f"d_lat_min rand[{idx}]",
        )


def test_rss_proper_response_edge_cases_parity() -> None:
    cmd_base = ActuatorCmd(delta=0.15, accel=1.8, hand_brake=False, indicator="RIGHT", hazard=True)
    p = RssParams()

    scenarios = [
        # 1. Empty object list
        (cmd_base, 10.0, 0.0, 1.85, 15.0, [], p, 0.0),
        # 2. Close longitudinal leader (unsafe) + farther unsafe leader (must pick closest gap)
        (
            cmd_base,
            10.0,
            0.0,
            1.85,
            20.0,
            [
                RssObject(s_rear=25.0, l=0.1, v=5.0, length=4.7, width=1.85, v_l=0.0),
                RssObject(s_rear=18.0, l=-0.2, v=10.0, length=4.5, width=1.8, v_l=0.0),
            ],
            p,
            0.0,
        ),
        # 3. Alongside object to the right (lat_unsafe_right -> delta <= 0)
        (
            ActuatorCmd(delta=0.2, accel=1.0, indicator="RIGHT"),
            10.0,
            0.0,
            1.85,
            15.0,
            [RssObject(s_rear=9.5, l=2.0, v=15.0, length=4.7, width=1.85, v_l=-0.5)],
            p,
            0.3,
        ),
        # 4. Alongside object to the left (lat_unsafe_left -> delta >= 0)
        (
            ActuatorCmd(delta=-0.2, accel=1.0, indicator="LEFT"),
            10.0,
            0.0,
            1.85,
            15.0,
            [RssObject(s_rear=9.5, l=-2.0, v=15.0, length=4.7, width=1.85, v_l=0.5)],
            p,
            -0.3,
        ),
        # 5. Simultaneous longitudinal + left + right unsafe (delta clamped to 0.0, accel <= -b_min)
        (
            ActuatorCmd(delta=0.25, accel=2.0),
            10.0,
            0.0,
            1.85,
            20.0,
            [
                RssObject(s_rear=15.0, l=0.0, v=5.0, length=4.7, width=1.85, v_l=0.0),
                RssObject(s_rear=9.0, l=2.0, v=18.0, length=4.7, width=1.85, v_l=-0.6),
                RssObject(s_rear=9.0, l=-2.0, v=18.0, length=4.7, width=1.85, v_l=0.6),
            ],
            p,
            0.0,
        ),
        # 6. Already braking harder than -b_min_lon (accel stays more negative)
        (
            ActuatorCmd(delta=0.0, accel=-7.5),
            10.0,
            0.0,
            1.85,
            20.0,
            [RssObject(s_rear=15.0, l=0.0, v=0.0, length=4.7, width=1.85, v_l=0.0)],
            p,
            0.0,
        ),
    ]

    for idx, (cmd, s_front, ego_l, ego_w, v, objs, params, v_l_ego) in enumerate(scenarios):
        py_res = py_rss.proper_response(cmd, s_front, ego_l, ego_w, v, objs, params, v_l_ego)
        c_res = native_proper_response(cmd, s_front, ego_l, ego_w, v, objs, params, v_l_ego)

        assert c_res.lon_unsafe == py_res.lon_unsafe, f"edge[{idx}] lon_unsafe mismatch"
        assert c_res.lat_unsafe_right == py_res.lat_unsafe_right, f"edge[{idx}] lat_r mismatch"
        assert c_res.lat_unsafe_left == py_res.lat_unsafe_left, f"edge[{idx}] lat_l mismatch"
        _assert_close(c_res.gap, py_res.gap, label=f"edge[{idx}].gap")
        _assert_close(c_res.d_min, py_res.d_min, label=f"edge[{idx}].d_min")
        _assert_close(c_res.cmd.accel, py_res.cmd.accel, label=f"edge[{idx}].cmd.accel")
        _assert_close(c_res.cmd.delta, py_res.cmd.delta, label=f"edge[{idx}].cmd.delta")
        assert c_res.cmd.hand_brake == py_res.cmd.hand_brake
        assert c_res.cmd.indicator == py_res.cmd.indicator
        assert c_res.cmd.hazard == py_res.cmd.hazard


def test_rss_proper_response_randomized_parity() -> None:
    rng = random.Random(303)
    for idx in range(60):
        params = RssParams(
            rho=rng.uniform(0.2, 0.9),
            a_max_lon=rng.uniform(1.0, 3.5),
            b_min_lon=rng.uniform(2.5, 5.5),
            b_max_lon=rng.uniform(5.0, 9.5),
            a_max_lat=rng.uniform(0.2, 1.2),
            b_min_lat=rng.uniform(0.4, 2.0),
            mu=rng.uniform(0.1, 0.6),
            lat_overlap_m=rng.uniform(0.5, 2.0),
        )
        cmd = ActuatorCmd(
            delta=rng.uniform(-0.5, 0.5),
            accel=rng.uniform(-6.0, 3.0),
            hand_brake=rng.choice([False, True]),
            indicator=rng.choice(["NONE", "LEFT", "RIGHT"]),
            hazard=rng.choice([False, True]),
        )
        s_front = rng.uniform(0.0, 500.0)
        ego_l = rng.uniform(-3.5, 3.5)
        ego_w = rng.uniform(1.6, 2.2)
        v_ego = rng.uniform(0.0, 35.0)
        v_l_ego = rng.uniform(-2.0, 2.0)

        n_objs = rng.randint(0, 6)
        objs = [
            RssObject(
                s_rear=s_front + rng.uniform(-12.0, 60.0),
                l=ego_l + rng.uniform(-4.5, 4.5),
                v=rng.uniform(0.0, 35.0),
                length=rng.uniform(2.0, 12.0),
                width=rng.uniform(0.8, 2.6),
                v_l=rng.uniform(-2.0, 2.0),
            )
            for _ in range(n_objs)
        ]

        py_res = py_rss.proper_response(cmd, s_front, ego_l, ego_w, v_ego, objs, params, v_l_ego)
        c_res = native_proper_response(cmd, s_front, ego_l, ego_w, v_ego, objs, params, v_l_ego)

        assert c_res.lon_unsafe == py_res.lon_unsafe, f"rand[{idx}] lon_unsafe mismatch"
        assert c_res.lat_unsafe_right == py_res.lat_unsafe_right, f"rand[{idx}] lat_r mismatch"
        assert c_res.lat_unsafe_left == py_res.lat_unsafe_left, f"rand[{idx}] lat_l mismatch"
        _assert_close(c_res.gap, py_res.gap, label=f"rand[{idx}].gap")
        _assert_close(c_res.d_min, py_res.d_min, label=f"rand[{idx}].d_min")
        _assert_close(c_res.cmd.accel, py_res.cmd.accel, label=f"rand[{idx}].cmd.accel")
        _assert_close(c_res.cmd.delta, py_res.cmd.delta, label=f"rand[{idx}].cmd.delta")
        assert c_res.cmd.hand_brake == py_res.cmd.hand_brake
        assert c_res.cmd.indicator == py_res.cmd.indicator
        assert c_res.cmd.hazard == py_res.cmd.hazard


# ---------------------------------------------------------------------------
# 3. C++20 vs Python Longitudinal controller parity
# ---------------------------------------------------------------------------


def test_longitudinal_ff_helpers_parity() -> None:
    veh_variants = [
        VehicleParams(),
        VehicleParams(drag_coeff=4.0e-4, rolling_accel=0.18),
        VehicleParams(drag_coeff=0.0, rolling_accel=0.0),
    ]
    speeds = [-2.0, -1e-9, 0.0, 1e-9, 0.5, 5.0, 15.0, 33.3]
    for veh in veh_variants:
        for v in speeds:
            _assert_close(
                native_resistance_ff(v, veh),
                py_longitudinal.resistance_ff(v, veh),
                label=f"resistance_ff(v={v})",
            )
            for a_kin in (-5.0, 0.0, 2.5):
                _assert_close(
                    native_kinematic_to_command(a_kin, v, veh),
                    py_longitudinal.kinematic_to_command(a_kin, v, veh),
                    label=f"kinematic_to_command(a={a_kin}, v={v})",
                )


def test_longitudinal_multitick_step_ramp_antiwindup_standstill_parity() -> None:
    veh = VehicleParams()
    cfg = SpeedCtlConfig()
    dt = 0.05

    # Build a 140-tick profile exercising:
    # - standstill hold (ticks 0..9)
    # - aggressive step up triggering upper saturation & anti-windup (ticks 10..49)
    # - steady cruise (ticks 50..74)
    # - ramp down triggering lower saturation & anti-windup (ticks 75..114)
    # - stop & standstill hold recovery (ticks 115..139)
    profile: list[tuple[float, float]] = []
    for t in range(140):
        if t < 10:
            profile.append((0.0, 0.0))
        elif t < 50:
            profile.append((25.0, 1.5))
        elif t < 75:
            profile.append((15.0, 0.0))
        elif t < 115:
            frac = (t - 75) / 40.0
            profile.append((max(0.0, 15.0 * (1.0 - frac)), -2.5))
        else:
            profile.append((0.0, 0.0))

    py_mem = SpeedCtlMemory()
    c_mem = SpeedCtlMemory()
    v_py = 0.0
    v_c = 0.0

    for tick, (v_ref, a_ref) in enumerate(profile):
        py_cmd, py_mem = py_longitudinal.speed_step(v_ref, a_ref, v_py, dt, py_mem, veh, cfg)
        c_cmd, c_mem = native_speed_step(v_ref, a_ref, v_c, dt, c_mem, veh, cfg)

        assert c_cmd.source == py_cmd.source
        assert c_cmd.ok == py_cmd.ok
        _assert_close(c_cmd.accel, py_cmd.accel, label=f"tick[{tick}].accel")
        _assert_close(c_mem.integral, py_mem.integral, label=f"tick[{tick}].integral")

        # Advance simple longitudinal plant for both paths independently
        v_py = max(0.0, v_py + (py_cmd.accel - py_longitudinal.resistance_ff(v_py, veh)) * dt)
        v_c = max(0.0, v_c + (c_cmd.accel - native_resistance_ff(v_c, veh)) * dt)
        _assert_close(v_c, v_py, label=f"tick[{tick}].v")


def test_longitudinal_randomized_and_non_finite_parity() -> None:
    rng = random.Random(404)
    for idx in range(60):
        veh = VehicleParams(
            drag_coeff=rng.uniform(0.0, 6.0e-4),
            rolling_accel=rng.uniform(0.0, 0.3),
        )
        cfg = SpeedCtlConfig(
            kp=rng.uniform(0.1, 2.5),
            ki=rng.uniform(0.0, 1.0),
            i_max=rng.uniform(0.2, 3.0),
            a_min=rng.uniform(-6.0, -1.0),
            a_max=rng.uniform(0.5, 4.0),
            use_resistance_ff=rng.choice([True, False]),
        )
        v_ref = rng.uniform(-1.0, 35.0)
        a_ref = rng.uniform(-4.0, 3.0)
        v = rng.uniform(0.0, 35.0)
        dt = rng.uniform(0.01, 0.2)
        mem = SpeedCtlMemory(integral=rng.uniform(-cfg.i_max, cfg.i_max))

        py_cmd, py_mem = py_longitudinal.speed_step(v_ref, a_ref, v, dt, mem, veh, cfg)
        c_cmd, c_mem = native_speed_step(v_ref, a_ref, v, dt, mem, veh, cfg)

        assert c_cmd.source == py_cmd.source
        _assert_close(c_cmd.accel, py_cmd.accel, label=f"lon_rand[{idx}].accel")
        _assert_close(c_mem.integral, py_mem.integral, label=f"lon_rand[{idx}].integral")

    # Non-finite input must raise ValueError in both Python and native
    veh = VehicleParams()
    cfg = SpeedCtlConfig()
    mem = SpeedCtlMemory()
    for bad_args in [
        (math.nan, 0.0, 5.0, 0.05),
        (10.0, math.inf, 5.0, 0.05),
        (10.0, 0.0, -math.inf, 0.05),
        (10.0, 0.0, 5.0, math.nan),
    ]:
        with pytest.raises(ValueError):
            py_longitudinal.speed_step(*bad_args, mem, veh, cfg)
        with pytest.raises(ValueError):
            native_speed_step(*bad_args, mem, veh, cfg)


# ---------------------------------------------------------------------------
# 4. Strangler-pattern switch (`impl="python"` default vs `impl="native"`)
# ---------------------------------------------------------------------------


def test_strangler_switch_default_and_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_IMPL == "python"

    # Default selects Python reference implementations
    rss_default = select_impl("rss")
    lon_default = select_impl("longitudinal")
    assert rss_default is py_rss
    assert lon_default is py_longitudinal

    # Explicit opt-in selects native C++20 wrappers
    rss_native = select_impl("rss", impl="native")
    lon_native = select_impl("longitudinal", impl="native")
    assert rss_native is NativeRss
    assert lon_native is NativeLongitudinal

    # Both expose identical call signatures and produce matching results
    _assert_close(
        rss_native.d_lon_min(20.0, 10.0),
        rss_default.d_lon_min(20.0, 10.0),
        label="select_impl(rss).d_lon_min",
    )
    veh = VehicleParams()
    cfg = SpeedCtlConfig()
    py_cmd, py_mem = lon_default.speed_step(15.0, 0.5, 10.0, 0.05, SpeedCtlMemory(), veh, cfg)
    c_cmd, c_mem = lon_native.speed_step(15.0, 0.5, 10.0, 0.05, SpeedCtlMemory(), veh, cfg)
    _assert_close(c_cmd.accel, py_cmd.accel, label="select_impl(lon).accel")
    _assert_close(c_mem.integral, py_mem.integral, label="select_impl(lon).integral")

    # Invalid arguments raise ValueError
    with pytest.raises(ValueError):
        select_impl("nonexistent")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        select_impl("rss", impl="rust")  # type: ignore[arg-type]

    # Missing library raises FileNotFoundError by default, or falls back when fallback=True
    missing = REPO_ROOT / "build" / "does_not_exist_libadas_native.so"
    monkeypatch.setenv("ADAS_NATIVE_LIB_PATH", str(missing))
    assert is_native_available() is False
    with pytest.raises(FileNotFoundError):
        select_impl("rss", impl="native")
    assert select_impl("rss", impl="native", fallback=True) is py_rss
    assert select_impl("longitudinal", impl="native", fallback=True) is py_longitudinal


# ---------------------------------------------------------------------------
# 5. Migration artifacts existence & parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "configs/stack/sim.yaml",
        "configs/stack/real.yaml",
        "configs/sensors/real_car_v1.yaml",
        "configs/eval/leaderboard.yaml",
        ".github/workflows/ci-cpp.yml",
        ".github/workflows/ci-rust.yml",
    ],
)
def test_migration_yaml_artifacts_exist_and_parse(rel_path: str) -> None:
    path = REPO_ROOT / rel_path
    assert path.is_file(), f"Missing migration YAML artifact: {rel_path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and len(data) > 0, f"YAML artifact {rel_path} parsed empty"


def test_migration_build_interface_and_adr_artifacts() -> None:
    # Cargo.toml
    cargo_path = REPO_ROOT / "Cargo.toml"
    assert cargo_path.is_file(), "Missing Cargo.toml"
    cargo_data = tomllib.loads(cargo_path.read_text(encoding="utf-8"))
    assert "workspace" in cargo_data
    members = cargo_data["workspace"].get("members", [])
    assert isinstance(members, list) and len(members) > 0

    # CMakeLists.txt
    cmake_path = REPO_ROOT / "CMakeLists.txt"
    assert cmake_path.is_file(), "Missing CMakeLists.txt"
    cmake_text = cmake_path.read_text(encoding="utf-8")
    assert "CMAKE_CXX_STANDARD 20" in cmake_text
    assert "adas_bindings" in cmake_text

    # FlatBuffers schema
    fbs_path = REPO_ROOT / "interfaces/msg/adas_core.fbs"
    assert fbs_path.is_file(), "Missing interfaces/msg/adas_core.fbs"
    fbs_text = fbs_path.read_text(encoding="utf-8")
    assert "namespace" in fbs_text and "table" in fbs_text

    # ADR-0004
    adr_path = REPO_ROOT / "docs/adr/0004-cpp20-compute-rust-services.md"
    assert adr_path.is_file(), "Missing docs/adr/0004-cpp20-compute-rust-services.md"
    adr_text = adr_path.read_text(encoding="utf-8")
    assert len(adr_text.strip()) > 100
    assert "C++20" in adr_text or "C++" in adr_text
    assert "Rust" in adr_text
