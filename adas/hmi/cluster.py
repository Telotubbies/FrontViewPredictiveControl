"""Instrument-cluster view of one logged tick: what the driver would read and hear (HMI-01).

[SIM-SURROGATE] Wording, priority and tones are PROPOSED design choices. No regulation text on
symbols, colours or sound levels was checked, and no human-factors test was done.

cluster(row) reads the RunLog columns, so surrogate runs, CARLA runs and replays show the same
thing. It only informs: nothing here feeds back into the control stack.
"""
from __future__ import annotations

import wave
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path as FsPath

import numpy as np

RED, AMBER, GREEN, WHITE = (230, 40, 40), (255, 176, 0), (40, 190, 90), (235, 235, 235)
_STATE_TEXT = {"ENGAGED": ("ADAS ON", GREEN), "STANDBY": ("ADAS READY", WHITE),
               "DEGRADED": ("ADAS LIMITED", AMBER), "MRM": ("TAKE OVER: STOPPING", RED),
               "SAFE_STOP": ("STOPPED: TAKE OVER", RED), "FAULT": ("ADAS FAULT", RED)}
# tone -> (frequency [Hz], on [s], period [s]); listed loudest claim first
TONES = {"BRAKE": (1200.0, 0.10, 0.15), "FCW": (1000.0, 0.10, 0.25),
         "TAKEOVER": (800.0, 0.25, 0.50), "HANDS": (700.0, 0.30, 1.00),
         "LANE": (350.0, 0.10, 0.20), "SIDE": (500.0, 0.10, 0.50)}
SAMPLE_RATE = 16000
_AMPLITUDE = 0.3


@dataclass(frozen=True, slots=True)
class Cluster:
    """Messages in priority order as (text, rgb), and the one tone to sound (None = silent)."""
    messages: tuple[tuple[str, tuple[int, int, int]], ...]
    tone: str | None


def cluster(row: Mapping) -> Cluster:
    """One tick of RunLog columns -> cluster content. A missing column shows nothing."""
    state, aeb, hmi = row.get("state", ""), row.get("aeb", "OFF"), row.get("hmi_level", "NONE")
    ind = row.get("indicator_cmd", "NONE")
    msgs: list[tuple[str, tuple[int, int, int]]] = []
    tones: set[str] = set()

    def show(active: bool, text: str, color: tuple[int, int, int], tone: str | None = None):
        if active:
            msgs.append((text, color))
            if tone:
                tones.add(tone)

    show(aeb in ("PARTIAL", "FULL"), "EMERGENCY BRAKING", RED, "BRAKE")
    show(aeb == "HOLD", "BRAKE HELD", RED)
    show(bool(row.get("fcw_on")) and aeb in ("OFF", "FCW"), "COLLISION WARNING: BRAKE", RED, "FCW")
    show(state in ("MRM", "FAULT"), *_STATE_TEXT.get(state, ("", RED)), "TAKEOVER")
    eyes = row.get("hmi_reason") == "EYES_OFF"
    show(hmi != "NONE", "EYES ON ROAD" if eyes else "HANDS ON WHEEL",
         AMBER if hmi == "VISUAL" else RED, None if hmi == "VISUAL" else "HANDS")
    show(row.get("ldw") == "WARN", "LANE DEPARTURE", AMBER, "LANE")
    show(bool(row.get("lka_active")), "LANE KEEP ASSIST", GREEN)
    for side, key in (("LEFT", "bsw_left"), ("RIGHT", "bsw_right")):
        level = int(row.get(key, 0))
        show(level >= 1, f"VEHICLE {side}", AMBER, "SIDE" if level >= 2 else None)
    show(bool(row.get("hazard_lights")), "HAZARD LIGHTS", AMBER)
    show(ind in ("LEFT", "RIGHT"), f"INDICATOR {ind}", GREEN)
    show(bool(row.get("acc_gap_short")) and row.get("acc", "OFF") != "OFF",
         "ACC GAP SET BELOW 2 s", AMBER)
    show(state in _STATE_TEXT and state not in ("MRM", "FAULT"), *_STATE_TEXT.get(state, ("", WHITE)))
    return Cluster(tuple(msgs), next((t for t in TONES if t in tones), None))


def tone_track(tones: Iterable[str | None], dt: float) -> np.ndarray:
    """Per-tick tones -> int16 mono samples at SAMPLE_RATE; a pattern restarts when it changes."""
    n, out, prev, age = int(round(dt * SAMPLE_RATE)), [], None, 0
    for tone in tones:
        age = age + n if tone == prev else 0
        prev = tone
        if tone is None:
            out.append(np.zeros(n, np.int16))
            continue
        f, on, period = TONES[tone]
        t = (age + np.arange(n)) / SAMPLE_RATE
        out.append((_AMPLITUDE * 32767 * np.sin(2 * np.pi * f * t) * (t % period < on))
                   .astype(np.int16))
    return np.concatenate(out) if out else np.zeros(0, np.int16)


def write_wav(path: FsPath, rows: Mapping, dt: float) -> FsPath:
    """Warning sounds of a whole run (RunLog.rows columns) as a WAV file next to the recording."""
    keys = [k for k in rows if k not in ("actors", "lm_obs")]
    tones = [cluster(dict(zip(keys, vals))).tone for vals in zip(*(rows[k] for k in keys))]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(tone_track(tones, dt).tobytes())
    return path
