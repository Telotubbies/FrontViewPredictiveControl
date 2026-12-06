"""Sensor frame matching and the live sender, no CARLA."""
from types import SimpleNamespace
import subprocess
import sys
import json
import math
import socket
import struct
import threading
import time

import numpy as np
import pytest

from adas.carla_bridge.run_carla import COLUMNS
from adas.carla_bridge.sensors import FrameBuffer, SensorConfig, SensorFrame, SensorRig
from adas.road import tracks
from adas.viz import live_link
from adas.viz.live_link import LiveSender, LiveSession, pack


def _row():
    row = {k: 0.0 for k in COLUMNS}
    row.update(t=np.float64(0.05), state="LKA", collided=np.bool_(False), gap=math.nan,
               reasons=["a", "b"], lm_obs=[(1, 2)], s=1.0,
               actors=((7, 10.0, 0.0, 4.5, 1.8, 3.0),))
    return row


def _frame():
    eye = np.eye(4)
    eye[0, 3] = 1.5
    return SensorFrame(np.full((72, 128, 3), 90, np.uint8), np.zeros((5, 4), np.float32),
                       eye, eye.copy(), 0.0)


def _read(conn):
    def exact(n):
        buf = b""
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise EOFError
            buf += chunk
        return buf
    n = struct.unpack(">I", exact(4))[0]
    header = json.loads(exact(n))
    return header, {name: exact(size) for name, size in header["blobs"]}


def _server():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    return srv, srv.getsockname()[1]


def _sender(port):
    return LiveSender("127.0.0.1", port, tracks.straight(200.0), SensorConfig(width=128, height=72))


def test_take_returns_requested_and_drops_older():
    buf = FrameBuffer()
    for f in (1, 2, 3):
        buf.put(f, f"d{f}")
    assert buf.take(2, 0.1) == "d2"
    assert buf.take(1, 0.05) is None


def test_take_timeout_and_future_kept():
    buf = FrameBuffer()
    assert buf.take(5, 0.05) is None
    buf.put(9, "future")
    assert buf.take(5, 0.05) is None
    assert buf.take(9, 0.05) == "future"


def test_take_waits_for_a_put_from_another_thread():
    buf = FrameBuffer()
    threading.Timer(0.05, buf.put, (4, "x")).start()
    assert buf.take(4, 2.0) == "x"


def test_pack_round_trips_nan_and_blobs():
    msg = pack({"v": math.nan, "n": np.float32(1.5), "b": np.bool_(True)}, [("cam", b"abc"), ("lidar", b"")])
    n = struct.unpack(">I", msg[:4])[0]
    h = json.loads(msg[4:4 + n])
    assert math.isnan(h["v"]) and h["n"] == 1.5 and h["b"] is True
    assert h["blobs"] == [["cam", 3], ["lidar", 0]]
    assert msg[4 + n:] == b"abc"


def test_submit_never_blocks_and_counts_drops(monkeypatch):
    # short waits: idle seconds here made the later MPC timing test fail more often (likely E-core scheduling)
    monkeypatch.setattr(live_link, "FLUSH_S", 0.2)
    monkeypatch.setattr(live_link, "SOCKET_TIMEOUT_S", 0.2)
    s = _sender(1)  # nothing listens on port 1
    t0 = time.monotonic()
    for _ in range(20):
        s.submit(_row(), (0, 0, 0, 0), _frame())
    assert time.monotonic() - t0 < 0.05
    sent, dropped = s.close()
    assert sent == 0 and dropped == 20


def test_localhost_receives_messages_with_all_values():
    srv, port = _server()
    s = _sender(port)
    row = _row()
    s.submit(row, (1.0, 2.0, 0.5, 0.1), _frame())
    s.submit(row, (1.0, 2.0, 0.5, 0.1), None)
    conn, _ = srv.accept()
    h0, b0 = _read(conn)
    h1, b1 = _read(conn)
    assert s.close() == (2, 0)
    assert (h0["seq"], h1["seq"]) == (0, 1)
    assert b0["cam"][:2] == b"\xff\xd8" and len(b0["lidar"]) == 5 * 16
    assert h0["road"] and not h1.get("road")
    assert h1["blobs"] == [] and h1["lidar_to_world"] is None
    assert set(h0["values"]) == set(COLUMNS) - {"actors", "lm_obs"}
    assert h0["values"]["state"] == "LKA" and h0["values"]["collided"] is False
    assert math.isnan(h0["values"]["gap"]) and h0["ego"] == [1.0, 2.0, 0.5, 0.1]
    assert len(h0["actors"]) == 1 and len(h0["actors"][0]) == 4


def test_submit_snapshots_the_row():
    srv, port = _server()
    s = _sender(port)
    row = _row()
    s.submit(row, (0, 0, 0, 0), None)
    row["reasons"].append("late")
    row["state"] = "changed"
    conn, _ = srv.accept()
    h, _b = _read(conn)
    s.close()
    assert h["values"]["state"] == "LKA" and h["values"]["reasons"] == ["a", "b"]


def test_reconnect_starts_a_new_connection_with_whole_messages(monkeypatch):
    monkeypatch.setattr(live_link, "RECONNECT_S", 0.0)
    srv, port = _server()
    s = _sender(port)
    s.submit(_row(), (0, 0, 0, 0), None)
    first, _ = srv.accept()
    _read(first)
    first.close()
    for _ in range(10):  # the sender notices the dead peer on a later send
        s.submit(_row(), (0, 0, 0, 0), _frame())
        time.sleep(0.1)
    srv.settimeout(2.0)
    second, _ = srv.accept()
    h, blobs = _read(second)  # first thing on the new socket is a header, not a partial tail
    s.close()
    assert h["road"] and blobs  # and the new connection gets the road again


def test_rig_spawn_failure_destroys_what_was_spawned():
    destroyed = []

    class A:
        def listen(self, cb): pass
        def stop(self): pass
        def destroy(self): destroyed.append(self)

    class World:
        n = 0
        def get_blueprint_library(self):
            return self
        def find(self, name):
            return type("BP", (), {"set_attribute": lambda *a: None})()
        def spawn_actor(self, bp, tf, attach_to=None):
            World.n += 1
            if World.n == 2:
                raise RuntimeError("blocked")
            return A()

    carla = type("C", (), {"Transform": lambda *a, **k: None, "Location": lambda *a, **k: None})
    sess = type("S", (), {"world": World(), "_carla": carla, "vehicle": object()})()
    with pytest.raises(RuntimeError):
        SensorRig(sess, SensorConfig())
    assert len(destroyed) == 1


def test_live_session_step_swallows_failures():
    class Boom:
        def __getattr__(self, name):
            raise RuntimeError("boom")
    live = LiveSession(Boom(), Boom())
    live.step(Boom(), {"t": [0.0]})  # must not raise
    live.close()  # must not raise either


def test_live_session_stops_waiting_for_a_dead_sensor():
    calls, sent = [], []
    rig = type("R", (), {"take": lambda self, f: calls.append(f)})()
    sender = type("T", (), {"submit": lambda self, row, ego, frame: sent.append(frame)})()
    tf = SimpleNamespace(location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                         rotation=SimpleNamespace(yaw=0.0))
    sess = SimpleNamespace(world=SimpleNamespace(get_snapshot=lambda: SimpleNamespace(frame=1)),
                           vehicle=SimpleNamespace(get_transform=lambda: tf))
    live = LiveSession(rig, sender)
    for _ in range(10):
        live.step(sess, {"t": [0.0]})
    assert len(calls) == 3 and sent == [None] * 10


def test_run_carla_does_not_import_the_live_link():
    code = "import sys, adas.carla_bridge.run_carla; assert 'adas.viz.live_link' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def _msg(row, path=None):
    from adas.road.path import Path
    path = path or Path.from_curvature(lambda s: 0.0, 200.0)
    s = LiveSender.__new__(LiveSender)
    s._path, s._road_due = path, False
    raw = s._message(1, row, (0, 0, 0, 0), None)
    n = struct.unpack(">I", raw[:4])[0]
    return json.loads(raw[4:4 + n])


def _rich_row():
    row = _row()
    row.update(s=10.0, e_y=0.0, e_y_ref=0.0, v=10.0, gap=20.0, v_limit=13.9, lon_src="ACC",
               sig_color="RED", sig_gap=30.0, sig_id="727", sig_stop=40.0, sig_ran_red=False,
               actors=((7, 25.0, 0.0, 4.5, 1.8, 3.0), (8, 25.0, 3.5, 4.5, 1.8, 3.0),
                       (9, 40.0, 0.0, 0.8, 0.5, 1.0)))
    return row


def test_header_has_rules_cluster_objects_path_signal():
    h = _msg(_rich_row())
    assert [r[0] for r in h["rules"]][0] == "SPEED LIMIT" and len(h["rules"]) == 5
    assert all(len(c[1]) == 3 for c in h["cluster"])
    assert [o["id"] for o in h["objects"]] == [7, 8, 9]
    assert [o["lead"] for o in h["objects"]] == [True, False, False]
    assert [o["vru"] for o in h["objects"]] == [False, False, True]
    assert len(h["objects"][0]["box"]) == 4 and h["objects"][0]["speed"] == 3.0
    assert len(h["path_ahead"]) == 31 and h["path_ahead"][0] == [10.0, 0.0]
    assert h["path_ahead"][1] == [12.0, 0.0]
    sig = h["signal"]
    assert sig["color"] == "RED" and sig["gap"] == 30.0 and sig["id"] == "727"
    assert sig["stop_line"] == [[40.0, -1.75], [40.0, 1.75]]


def test_steer_deg_present_only_when_the_row_has_delta():
    h = _msg({**_rich_row(), "delta": math.radians(5.0)})
    assert abs(h["steer_deg"] - 5.0) < 1e-9
    bare = {"t": 0.0, "state": "LKA", "actors": ()}
    assert abs(_msg({**bare, "delta_cmd": 0.1})["steer_deg"] - math.degrees(0.1)) < 1e-9
    assert "steer_deg" not in _msg(bare)
    assert "steer_deg" not in _msg({**bare, "delta": math.nan})


def test_signal_cam_color_comes_from_the_camera_column_or_is_null():
    assert _msg(_rich_row())["signal"]["cam_color"] is None
    for given, want in (("GREEN", "GREEN"), ("", None), (None, None)):
        row = {**_rich_row(), "cam_sig_color": given}
        assert _msg(row)["signal"]["cam_color"] == want


def test_header_carries_the_cluster_tone():
    assert _msg({"t": 0.0, "state": "LKA", "actors": (), "aeb": "FULL"})["tone"] is not None
    assert _msg({"t": 0.0, "state": "LKA", "actors": ()})["tone"] is None


def test_old_row_without_new_columns_never_raises():
    row = {"t": 0.0, "state": "LKA", "actors": ()}
    h = _msg(row)
    assert {r[1] for r in h["rules"]} == {"NA"} and h["signal"] is None
    assert h["objects"] == [] and h["path_ahead"] == []


def test_header_json_is_valid_with_nan():
    row = _rich_row()
    row.update(gap=math.nan, sig_gap=math.nan, v_limit=math.nan)
    h = _msg(row)
    json.loads(json.dumps(h))


@pytest.mark.parametrize("bad", [{"bsw_left": math.nan}, {"bsw_left": None},
                                 {"actors": ((7, 25.0, None, 4.5, 1.8, 3.0),)}])
def test_bad_column_drops_only_its_section(bad):
    row = _rich_row()
    row.update(bad)
    h = _msg(row)
    assert h["values"]["state"] == "LKA" and len(h["rules"]) == 5 and h["path_ahead"]


def test_section_failure_is_counted_and_first_error_kept():
    from adas.road.path import Path
    s = LiveSender.__new__(LiveSender)
    s._path, s._road_due = Path.from_curvature(lambda s: 0.0, 200.0), False
    row = _rich_row()
    row["bsw_left"] = None
    s._message(1, row, (0, 0, 0, 0), None)
    s._message(2, row, (0, 0, 0, 0), None)
    assert s._section_errors == 2 and "cluster" in s._section_first


def test_ran_red_is_held_for_five_seconds_of_sim_time():
    s = LiveSender.__new__(LiveSender)
    s._ran_red_until = -math.inf
    flags = [s._hold_ran_red({"t": t, "sig_ran_red": r}).get("ran_red_hold")
             for t, r in ((0.0, False), (1.0, True), (4.9, False), (6.1, False))]
    assert flags == [False, True, True, False]


def test_ran_red_latch_accepts_numpy_and_one_and_resets():
    s = LiveSender.__new__(LiveSender)
    s._ran_red_until = -math.inf
    hold = lambda t, r: s._hold_ran_red({"t": t, "sig_ran_red": r}).get("ran_red_hold")  # noqa: E731
    assert hold(0.0, np.True_) is True
    s._ran_red_until = -math.inf
    assert hold(0.0, 1.0) is True
    assert hold(1.0, False) is True and hold(6.0, False) is False
    s._ran_red_until = -math.inf
    assert hold(math.nan, True) is False and hold(None, True) is False   # NaN/None t: no hold
    assert s._ran_red_until == -math.inf
    hold(10.0, True)
    assert hold(11.0, False) is True
    assert hold(0.0, False) is False and s._ran_red_until == -math.inf   # t went back: reset


def test_message_build_error_skips_frame_and_keeps_socket():
    s = LiveSender.__new__(LiveSender)
    closed = []
    s._sock, s._last_try = object(), 0.0
    s._disconnect = lambda: closed.append(1)
    s._message = lambda *a: 1 / 0
    assert s._send((0, {}, (0, 0, 0, 0), None, None)) is False
    assert closed == [] and s._sock is not None
