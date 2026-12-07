"""Live sound: tones equal the cluster tones, newest wins, silence rules, a dead player is harmless."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros"))
import sound  # noqa: E402
from adas.hmi import cluster  # noqa: E402

CAT = [sys.executable, "-c", "import sys,shutil;shutil.copyfileobj(sys.stdin.buffer,open(sys.argv[1],'wb'))"]


def test_tones_match_cluster():
    assert sound.TONES == cluster.TONES and sound.SAMPLE_RATE == cluster.SAMPLE_RATE


def test_synth_matches_tone_track_and_restarts_on_change():
    s, seq = sound.Synth(), ["FCW"] * 5 + [None, "LANE", "LANE"]
    got = np.concatenate([s.chunk(t) for t in seq])
    ref = cluster.tone_track(seq, sound.CHUNK / sound.SAMPLE_RATE)
    assert np.abs(got.astype(int) - ref.astype(int)).max() <= 1  # float rounding only
    assert np.abs(got[:sound.CHUNK]).max() > 0 and not got[5 * sound.CHUNK:6 * sound.CHUNK].any()



def test_stale_and_none_are_silent_newest_wins(tmp_path):
    now, logs = [0.0], []
    p = sound.Player(logs.append, cmd=CAT + [str(tmp_path / "o.raw")], clock=lambda: now[0])
    p.stop.set()  # keep the writer thread out of the way; _current is what is under test
    p.set("FCW")
    p.set("LANE")
    assert p._current() == "LANE"
    now[0] = 0.6
    assert p._current() is None
    p.set("nonsense")
    assert p._current() is None
    p.close()


def test_stream_is_paced_and_silent_without_tone(tmp_path):
    out, logs = tmp_path / "o.raw", []
    p = sound.Player(logs.append, cmd=CAT + [str(out)])
    p.set("BRAKE")
    time.sleep(1.0)
    p.close()
    n = out.stat().st_size / 2
    assert 0.8 * sound.SAMPLE_RATE <= n <= 1.3 * sound.SAMPLE_RATE, n  # real time, no backlog
    a = np.frombuffer(out.read_bytes(), np.int16)
    assert a[:sound.SAMPLE_RATE // 2].any() and not a[int(0.7 * sound.SAMPLE_RATE):].any()  # stale -> silent
    assert logs == []


def test_missing_player_logs_once_and_set_is_harmless():
    logs = []
    p = sound.Player(logs.append, cmd=["no_such_player_xyz"])
    p.set("FCW")
    p.set("LANE")
    p.close()
    assert len(logs) == 1


def test_dead_player_logs_once_and_set_does_not_block():
    logs = []
    p = sound.Player(logs.append, cmd=[sys.executable, "-c", "pass"])
    time.sleep(0.5)
    t = time.monotonic()
    for _ in range(1000):
        p.set("FCW")
    assert time.monotonic() - t < 0.2 and len(logs) == 1
    p.close()


def test_close_kills_player():
    p = sound.Player(print, cmd=[sys.executable, "-c", "import sys;sys.stdin.buffer.read()"])
    proc = p.proc
    p.close()
    assert proc.poll() is not None
