"""signal_step: stop at red/yellow on simulator truth (PROPOSED thresholds)."""
from __future__ import annotations

import math

from adas.planning.signals import (LightColor, SignalConfig, SignalMemory, SignalObs,
                                   signal_step)

R, Y, G = LightColor.RED, LightColor.YELLOW, LightColor.GREEN
CFG = SignalConfig()
DT, JERK = 0.05, 2.0


def _drive(lights_at, s0, v0, secs, mem=None):
    """Point mass with the accel rate-limited to JERK; lights_at(t) -> tuple[SignalObs]."""
    s, v, a, mem = s0, v0, 0.0, mem or SignalMemory()
    peak, ran, trace = 0.0, 0, []
    for k in range(int(secs / DT)):
        out, mem = signal_step(lights_at(k * DT), s, v, mem, CFG)
        ran += out.ran_red
        want = 0.5 * (13.9 - v) if out.accel is None else out.accel   # cruise driver
        a += max(-JERK * DT, min(JERK * DT, want - a))
        v = max(0.0, v + a * DT)
        s += v * DT
        peak = max(peak, -a)
        trace.append((s, v, out))
    return s, v, peak, ran, trace


def _one(color, s_stop=80.0, lid="1"):
    return lambda t: (SignalObs(lid, s_stop, color(t) if callable(color) else color),)


def test_green_and_empty_pass() -> None:
    out, _ = signal_step((SignalObs("1", 50.0, G),), 0.0, 13.9, SignalMemory(), CFG)
    assert out.accel is None and not out.ran_red
    out, _ = signal_step((), 0.0, 0.0, SignalMemory(), CFG)
    assert out.accel is None and math.isnan(out.gap) and out.color is LightColor.UNKNOWN


def test_unknown_is_ignored() -> None:
    out, _ = signal_step((SignalObs("1", 20.0, LightColor.UNKNOWN),), 0.0, 13.9, SignalMemory(), CFG)
    assert out.accel is None


def test_red_from_80m_stops_short_and_holds() -> None:
    s, v, peak, ran, trace = _drive(_one(R), 0.0, 13.9, 30.0)
    assert 0.0 <= 80.0 - s <= 3.0 and v < 0.01 and peak <= 3.2 and ran == 0
    assert all(abs(x[0] - s) < 0.05 for x in trace[-200:])          # 10 s stopped


def test_green_releases_a_standing_car() -> None:
    s, v, *_ = _drive(_one(lambda t: R if t < 25 else G), 0.0, 13.9, 40.0)
    assert s > 82.0 and v > 3.0


def test_green_while_braking_drives_on() -> None:
    s, v, *_ = _drive(_one(lambda t: R if t < 3 else G), 0.0, 13.9, 15.0)
    assert s > 82.0 and v > 5.0


def test_yellow_at_20m_goes_and_red_later_runs_once() -> None:
    s, v, peak, ran, _ = _drive(_one(lambda t: Y if t < 0.5 else R, s_stop=20.0), 0.0, 13.9, 4.0)
    assert s > 20.0 and v > 12.0 and ran == 1 and peak < 0.5


def test_yellow_at_45m_stops() -> None:
    s, v, *_ = _drive(_one(Y, s_stop=45.0), 0.0, 13.9, 15.0)
    assert 0.0 <= 45.0 - s <= 3.0


def test_red_first_seen_at_10m_goes_and_reports() -> None:
    s, v, peak, ran, _ = _drive(_one(R, s_stop=10.0), 0.0, 13.9, 3.0)
    assert s > 10.0 and ran == 1 and peak < 0.5


def test_green_clears_the_go_latch() -> None:
    mem = SignalMemory()
    _, mem = signal_step((SignalObs("1", 20.0, Y),), 0.0, 13.9, mem, CFG)
    assert mem.go_id == "1"
    _, mem = signal_step((SignalObs("1", 20.0, G),), 1.0, 13.9, mem, CFG)
    assert mem.go_id == ""


def test_second_light_stops_the_car() -> None:
    lights = (SignalObs("1", 30.0, G), SignalObs("2", 87.0, R))
    s, v, *_ = _drive(lambda t: lights, 0.0, 13.9, 30.0)
    assert 0.0 <= 87.0 - s <= 3.0 and v < 0.01


def test_standing_between_margin_and_line_holds_red() -> None:
    out, mem = signal_step((SignalObs("1", 10.0, R),), 8.5, 0.0, SignalMemory(stopping=True), CFG)
    assert out.accel == -1.0 and out.stopping
    out, _ = signal_step((SignalObs("1", 10.0, R),), 8.5, 0.0, SignalMemory(), CFG)
    assert out.accel == -1.0


def test_far_light_ignored_beyond_look() -> None:
    out, _ = signal_step((SignalObs("1", 200.0, R),), 0.0, 13.9, SignalMemory(), CFG)
    assert out.accel is None and out.light_id == ""


# ---------------- full stack through run_scenario ----------------
def _stack_run(monkeypatch, enabled: bool):
    from dataclasses import replace

    from adas.sim import runner
    from adas.sim.scenario import catalogue

    real = runner._world_obs

    def with_lights(sc, k, t, *a):
        obs = real(sc, k, t, *a)
        return replace(obs, signals=(SignalObs("1", 250.0, R if t < 30.0 else G),))

    monkeypatch.setattr(runner, "_world_obs", with_lights)
    sc = replace(next(s for s in catalogue() if s.name == "LK-straight-50"), t_end=50.0)
    return runner.run_scenario(sc, 0, runner.RunConfig(signals_enabled=enabled))


def test_stack_ignores_lights_when_the_flag_is_off(monkeypatch) -> None:
    log = _stack_run(monkeypatch, False)
    assert "SIGNAL" not in set(log.col("lon_src")) and log.col("v")[-1] > 10.0


def test_stack_stops_at_red_stays_engaged_and_restarts(monkeypatch) -> None:
    import numpy as np
    log = _stack_run(monkeypatch, True)
    t, v, s = log.col("t"), log.col("v"), log.col("s")
    stand = (t > 28.5) & (t < 29.9)
    assert np.all(v[stand] < 0.05) and 236.0 < s[stand][-1] < 247.0   # rear axle, bumper 2-3 m behind line
    assert "SIGNAL" in set(log.col("lon_src")[t < 29.0])
    assert set(log.col("state")[t > 8.0]) == {"ENGAGED"}
    assert v[-1] > 5.0 and log.col("sig_ran_red").sum() == 0


def test_low_speed_red_stops_at_the_line_when_the_line_is_feasible() -> None:
    from adas.planning.signals import T_LAG
    bad = []
    for v0 in (1.0, 2.0, 3.0, 5.0):
        for d in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0):
            eff = d - v0 * T_LAG
            if eff <= 0.0 or v0 * v0 / (2.0 * eff) > CFG.a_commit:
                continue                      # the line cannot be made with the actuator lag
            s, v, _, ran, _ = _drive(_one(R, 100.0), 100.0 - d, v0, 90.0)
            if ran or s > 100.0 or v > 0.05:
                bad.append((v0, d, round(s, 2), ran))
    assert bad == []


def test_a_creeping_car_stops_when_the_light_flips_to_red() -> None:
    s, v, _, ran, _ = _drive(_one(lambda t: G if t < 0.5 else R, 100.0), 90.0, 1.0, 90.0)
    assert not ran and v < 0.05 and s <= 100.0


def test_red_in_the_crossing_tick_counts_as_running_it() -> None:
    mem = SignalMemory("", False, SignalObs("1", 50.0, G))
    out, _ = signal_step((SignalObs("1", 50.0, R),), 50.5, 10.0, mem, CFG)   # still reported
    assert out.ran_red


def test_stopping_demand_is_capped() -> None:
    from adas.planning.signals import MAX_STOP_DECEL
    out, _ = signal_step((SignalObs("1", 20.0, R),), 10.0, 6.0, SignalMemory(), CFG)
    mem = SignalMemory("", True, SignalObs("1", 20.0, R))
    out, _ = signal_step((SignalObs("1", 20.0, R),), 18.5, 12.0, mem, CFG)
    assert out.accel is not None and out.accel >= -MAX_STOP_DECEL


def test_a_long_red_hold_does_not_wind_up_the_speed_controller(monkeypatch) -> None:
    import numpy as np
    from dataclasses import replace

    from adas.sim import runner
    from adas.sim.scenario import catalogue
    real = runner._world_obs
    peaks = []
    dt_run = 0.05
    for green_at in (35.0, 95.0):
        def with_lights(sc, k, t, *a, _g=green_at):
            return replace(real(sc, k, t, *a), signals=(SignalObs("1", 250.0, R if t < _g else G),))
        monkeypatch.setattr(runner, "_world_obs", with_lights)
        sc = replace(next(s for s in catalogue() if s.name == "LK-straight-50"),
                     t_end=green_at + 25.0)
        log = runner.run_scenario(sc, 0, runner.RunConfig(signals_enabled=True))
        dt_run = float(np.diff(log.col("t"))[0])
        late = log.col("t") >= green_at
        ac = log.col("a_cmd")[late]
        peaks.append((np.nanmax(ac), np.nanmax(np.abs(np.diff(ac)) / dt_run), log.col("v")[late].max()))
    assert np.allclose(peaks[0], peaks[1], atol=0.05)
