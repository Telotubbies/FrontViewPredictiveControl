"""HMI-01: what the driver reads and hears, from logged columns and from a real surrogate run."""
import wave

import numpy as np
import pytest
from PIL import Image

from adas.hmi.cluster import SAMPLE_RATE, TONES, cluster, tone_track, write_wav
from adas.sim.runner import run_scenario
from adas.sim.scenario import catalogue


def _texts(**row) -> tuple[list[str], str | None]:
    c = cluster(row)
    return [m[0] for m in c.messages], c.tone


@pytest.mark.parametrize("row, text, tone", [
    ({"aeb": "FULL", "fcw_on": True}, "EMERGENCY BRAKING", "BRAKE"),
    ({"aeb": "FCW", "fcw_on": True}, "COLLISION WARNING: BRAKE", "FCW"),
    ({"state": "MRM"}, "TAKE OVER: STOPPING", "TAKEOVER"),
    ({"state": "DEGRADED"}, "ADAS LIMITED", None),
    ({"hmi_level": "VISUAL", "hmi_reason": "HANDS_OFF"}, "HANDS ON WHEEL", None),
    ({"hmi_level": "ACOUSTIC", "hmi_reason": "EYES_OFF"}, "EYES ON ROAD", "HANDS"),
    ({"ldw": "WARN"}, "LANE DEPARTURE", "LANE"),
    ({"lka_active": True}, "LANE KEEP ASSIST", None),
    ({"bsw_left": 1}, "VEHICLE LEFT", None),
    ({"bsw_right": 2}, "VEHICLE RIGHT", "SIDE"),
    ({"acc_gap_short": True, "acc": "FOLLOW"}, "ACC GAP SET BELOW 2 s", None),
])
def test_each_warning_has_its_text_and_tone(row, text, tone):
    assert _texts(**row) == ([text], tone)


def test_braking_outranks_everything_else_on_both_channels():
    texts, tone = _texts(aeb="PARTIAL", fcw_on=True, ldw="WARN", bsw_left=2, state="MRM",
                         hmi_level="ACOUSTIC", hmi_reason="HANDS_OFF")
    assert texts[0] == "EMERGENCY BRAKING" and tone == "BRAKE"
    assert "COLLISION WARNING: BRAKE" not in texts
    assert {"LANE DEPARTURE", "VEHICLE LEFT", "HANDS ON WHEEL"} <= set(texts)


def test_nothing_active_is_silent_and_gap_notice_needs_acc():
    assert _texts() == ([], None)
    assert _texts(acc_gap_short=True, acc="OFF") == ([], None)


def test_tone_track_pattern_and_silence():
    track = tone_track([None] * 10 + ["FCW"] * 10, 0.05)
    assert track.dtype == np.int16 and len(track) == int(1.0 * SAMPLE_RATE)
    assert not track[:SAMPLE_RATE // 2].any()
    f, on, period = TONES["FCW"]
    beep = track[SAMPLE_RATE // 2:]
    assert beep[: int(on * SAMPLE_RATE)].any()
    assert not beep[int(on * SAMPLE_RATE) + 1: int(period * SAMPLE_RATE)].any()


def test_aeb_run_warns_before_it_brakes_and_writes_sound(tmp_path):
    sc = next(s for s in catalogue() if s.name.startswith("AEB") or "AEB" in s.tags)
    run = run_scenario(sc, seed=0)
    keys = [k for k in run.rows if k not in ("actors", "lm_obs")]
    tones = [cluster(dict(zip(keys, v))).tone for v in zip(*(run.rows[k] for k in keys))]
    assert "BRAKE" in tones and "FCW" in tones[:tones.index("BRAKE")]
    path = write_wav(tmp_path / "hmi.wav", run.rows, run.dt)
    with wave.open(str(path)) as w:
        assert w.getnframes() == pytest.approx(len(tones) * run.dt * SAMPLE_RATE, abs=1)
        assert np.frombuffer(w.readframes(-1), np.int16).any()


def test_overlay_draws_the_banner():
    from adas.viz.overlay import draw_cluster
    img = Image.new("RGB", (400, 200))
    draw_cluster(img, {"aeb": "FULL"})
    assert np.asarray(img)[..., 0].max() == 230
