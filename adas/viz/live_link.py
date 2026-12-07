"""Live link from a CARLA run to the ROS node on PC B [SIM-CARLA, not validated].

Message: 4-byte big-endian header length, UTF-8 JSON header, then the blobs named in
header["blobs"] ([[name, nbytes], ...]). Everything is in the CARLA frame, SI units.
LiveSender.submit never blocks the control loop: a queue of 4 drops its oldest entry.
"""
from __future__ import annotations

import copy
import io
import json
import logging
import math
import socket
import struct
import threading
import time
from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image

from adas.carla_bridge.sensors import SensorConfig, SensorFrame, SensorRig
from adas.hmi.cluster import cluster
from adas.hmi.rules_view import rules_status
from adas.road.path import Path
from adas.viz.camera_math import intrinsics
from adas.viz.overlay import draw_overlay
from adas.viz.scene import (
    EGO_LENGTH,
    EGO_WIDTH,
    LANE_WIDTH,
    actor_box,
    boundary_polylines,
    offset_point,
)

log_ = logging.getLogger("adas.viz.live_link")
DEFAULT_PORT = 5600
QUEUE_MAX, SOCKET_TIMEOUT_S, RECONNECT_S, FLUSH_S = 4, 2.0, 1.0, 2.0
ROAD_EVERY, JPEG_QUALITY = 20, 80
MAX_MISSES = 3        # consecutive missing sensor frames before the run stops waiting for them
NOT_VALUES = ("actors", "lm_obs", "ran_red_hold")
RAN_RED_HOLD_S = 5.0                  # simulated time the RAN RED violation stays shown
LEAD_RANGE_M, VRU_MAX_WIDTH_M, VRU_MAX_LENGTH_M = 100.0, 1.2, 2.5
AHEAD_STEP_M, AHEAD_LEN_M = 2.0, 60.0
ROUTE_STEP_M = 5.0


def _f(row: dict, key: str) -> float:
    try:
        return float(row.get(key, math.nan))
    except (TypeError, ValueError):
        return math.nan


def _truthy(v) -> bool:
    """True, np.True_, 1.0 and "True" count; None, NaN, 0 and other text do not."""
    if isinstance(v, str):
        return v == "True"
    try:
        return bool(v) and not math.isnan(float(v))
    except (TypeError, ValueError):
        return False


def _objects(path: Path, row: dict) -> list[dict]:
    s, e_y = _f(row, "s"), _f(row, "e_y")
    best, best_d = None, LEAD_RANGE_M
    acts = row.get("actors", ())
    for i, a in enumerate(acts):
        d = a[1] - s - 0.5 * EGO_LENGTH   # shortcut: row s is the reference point, front bumper ~ s + L/2
        if 0.0 < d < best_d and abs(a[2] - e_y) < 0.5 * (EGO_WIDTH + a[4]):
            best, best_d = i, d
    return [{"id": a[0], "box": actor_box(path, *a[1:5]).tolist(), "speed": a[5],
             "lead": i == best, "vru": a[4] < VRU_MAX_WIDTH_M and a[3] < VRU_MAX_LENGTH_M}
            for i, a in enumerate(acts)]


def _cluster_parts(row: dict) -> tuple[list, str | None]:
    """(messages as [text, rgb], tone) from one cluster(row) call."""
    c = cluster(row)
    return [[t, list(rgb)] for t, rgb in c.messages], c.tone


def _path_ahead(path: Path, s: float) -> list[list[float]]:
    if math.isnan(s):
        return []
    n = int(AHEAD_LEN_M / AHEAD_STEP_M) + 1
    return [list(offset_point(path, min(s + k * AHEAD_STEP_M, path.length), 0.0)[:2])
            for k in range(n)]


def _route_xy(path: Path) -> list[list[float]]:
    """Downsampled full A->B route polyline [[x, y], ...] in CARLA world frame (~ROUTE_STEP_M spacing)."""
    length = float(path.length)
    if not math.isfinite(length) or length <= 0.0:
        return []
    n = max(1, int(math.ceil(length / ROUTE_STEP_M)))
    ss = np.linspace(0.0, length, n + 1)
    xs = np.interp(ss, path.s, path.x)
    ys = np.interp(ss, path.s, path.y)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in zip(xs, ys)]


def _ai_objects_from_actors(path: Path, row: dict) -> list[dict]:
    """Convert perceived/tracked row['actors'] tuples into scene3d-compatible ai_objects dicts."""
    out = []
    for a in row.get("actors", ()):
        oid, s_rear, l_off, length, width = a[0], float(a[1]), float(a[2]), float(a[3]), float(a[4])
        x, y, psi = offset_point(path, s_rear + 0.5 * length, l_off)
        is_vru = width < VRU_MAX_WIDTH_M and length < VRU_MAX_LENGTH_M
        out.append({
            "id": int(oid) if isinstance(oid, (int, np.integer)) else oid,
            "x": float(x),
            "y": float(y),
            "length": length,
            "width": width,
            "yaw": float(psi),
            "cls": "pedestrian" if is_vru else "vehicle",
        })
    return out


def _signal(path: Path, row: dict) -> dict | None:
    stop = _f(row, "sig_stop")
    if str(row.get("sig_color") or "") not in ("RED", "YELLOW", "GREEN") or math.isnan(stop):
        return None
    half = 0.5 * LANE_WIDTH
    cam = str(row.get("cam_sig_color") or "")      # camera colour: logged only with --lights
    return {"color": row["sig_color"], "gap": _f(row, "sig_gap"), "id": row.get("sig_id"),
            "cam_color": cam or None,
            "stop_line": [list(offset_point(path, stop, lat)[:2]) for lat in (-half, half)]}


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)                      # non-numeric columns must not break the message


def pack(header: dict, blobs: list[tuple[str, bytes]]) -> bytes:
    head = dict(header, blobs=[[name, len(data)] for name, data in blobs])
    raw = json.dumps(head, default=_json_default).encode("utf-8")   # NaN stays NaN
    return struct.pack(">I", len(raw)) + raw + b"".join(data for _, data in blobs)


_TWIN_KEYS = ("can", "shield", "ai_perception", "ai_objects")


def build_header(
    seq: int,
    row: dict,
    ego,
    path: Path,
    section=None,
    twin: Mapping[str, Any] | None = None,
    fsd: Mapping[str, Any] | None = None,
) -> dict:
    """Build the JSON header dict for one live-link frame; twin and fsd are opt-in."""
    sec = section or (lambda _name, fn, _fb: fn())
    shown = sec("cluster", lambda: _cluster_parts(row), ([], None))
    head: dict[str, Any] = {
        "seq": seq,
        "t": row.get("t"),
        "ego": list(ego),
        "lidar_to_world": None,
        "actors": sec("actors", lambda: [actor_box(path, *a[1:5]).tolist()
                                         for a in row.get("actors", ())], []),
        "values": {k: v for k, v in row.items() if k not in NOT_VALUES},
        "rules": sec("rules", lambda: [[r.rule, r.level, r.text]
                                       for r in rules_status(row)], []),
        "cluster": shown[0],
        "tone": shown[1],
        "objects": sec("objects", lambda: _objects(path, row), []),
        "path_ahead": sec("path_ahead", lambda: _path_ahead(path, _f(row, "s")), []),
        "signal": sec("signal", lambda: _signal(path, row), None),
    }
    for key in ("delta", "delta_cmd"):    # same preference as the 3D view
        if math.isfinite(_f(row, key)):
            head["steer_deg"] = math.degrees(_f(row, key))
            break
    if twin is not None:
        for k in _TWIN_KEYS:
            if k in twin:
                head[k] = twin[k]
    elif row.get("actors"):
        head["ai_objects"] = sec("ai_objects", lambda: _ai_objects_from_actors(path, row), [])
        head["ai_active"] = True
    elif _truthy(row.get("ai_active")):
        head["ai_objects"] = []
        head["ai_active"] = True
    if fsd is not None:
        head["fsd"] = fsd
    return head


class LiveSender:
    _ran_red_until, _section_errors, _section_first = -math.inf, 0, None
    _fsd = False
    _ai_active = False

    def __init__(self, host: str, port: int, path: Path, cfg: SensorConfig = SensorConfig(),
                 fsd: bool = False):
        self._addr, self._path, self._cfg, self._fsd = (host, port), path, cfg, fsd
        self._K = intrinsics(cfg.width, cfg.height, cfg.fov)
        self._q: deque = deque()
        self._cv = threading.Condition()
        self._busy, self._stop, self._seq = False, False, 0
        self._sent = self._dropped = 0
        self._sock, self._last_try, self._road_due = None, -RECONNECT_S, True
        self._thread = threading.Thread(target=self._run, name="live-sender", daemon=True)
        self._thread.start()

    def submit(
        self,
        row: dict,
        ego_pose,
        frame: SensorFrame | None,
        twin: Mapping[str, Any] | None = None,
    ) -> None:
        twin_cp = copy.deepcopy(twin) if twin is not None else None
        item = (self._seq, self._hold_ran_red(copy.deepcopy(row)),
                tuple(float(v) for v in ego_pose), frame, twin_cp)
        self._seq += 1
        with self._cv:
            if len(self._q) >= QUEUE_MAX:
                self._q.popleft()
                self._dropped += 1
            self._q.append(item)
            self._cv.notify()

    def _hold_ran_red(self, row: dict) -> dict:
        """Latch at enqueue, before the queue can drop the one tick that carries ran_red."""
        t = _f(row, "t")
        if math.isnan(t):                                  # no usable time: no hold, latch kept
            row["ran_red_hold"] = False
            return row
        if t < self._ran_red_until - RAN_RED_HOLD_S:       # time went back (new run): forget
            self._ran_red_until = -math.inf
        if _truthy(row.get("sig_ran_red")):
            self._ran_red_until = t + RAN_RED_HOLD_S
        row["ran_red_hold"] = t < self._ran_red_until
        return row

    def _section(self, name: str, fn, fallback):
        """A failing header section is dropped alone: counted, first error kept and logged."""
        try:
            return fn()
        except Exception as exc:
            self._section_errors += 1
            if self._section_first is None:
                self._section_first = f"{name}: {exc!r}"
                log_.warning("live link: header section failed (first error): %s",
                             self._section_first)
            return fallback

    def close(self) -> tuple[int, int]:
        end = time.monotonic() + FLUSH_S
        with self._cv:
            while (self._q or self._busy) and time.monotonic() < end:
                self._cv.wait(0.05)
            self._stop = True
            self._dropped += len(self._q)
            self._q.clear()
            self._cv.notify_all()
        self._thread.join(1.0)
        self._disconnect()
        return self._sent, self._dropped + (self._thread.is_alive() and self._busy)

    # ---- sender thread
    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._cv.wait(0.1)
                if self._stop:
                    return
                item, self._busy = self._q.popleft(), True
            try:
                ok = self._send(item)
            except Exception as exc:            # one bad frame must not end the link
                log_.warning("live link: message %d failed: %r", item[0], exc)
                self._disconnect()
                ok = False
            with self._cv:
                self._busy = False
                self._sent, self._dropped = self._sent + ok, self._dropped + (not ok)
                self._cv.notify_all()

    def _connect(self) -> bool:
        if self._sock is not None:
            return True
        if time.monotonic() - self._last_try < RECONNECT_S:
            return False
        self._last_try = time.monotonic()
        try:
            self._sock = socket.create_connection(self._addr, timeout=SOCKET_TIMEOUT_S)
            self._road_due = True               # a new connection starts with the road
        except OSError as exc:
            log_.warning("live link: cannot connect to %s:%d: %r", *self._addr, exc)
        return self._sock is not None

    def _disconnect(self) -> None:
        sock, self._sock = self._sock, None     # a partly sent message dies with its socket
        if sock is not None:
            sock.close()

    def _send(self, item) -> bool:
        if not self._connect():
            return False
        try:
            data = self._message(*item)
        except Exception as exc:                # a bad frame is skipped; the link stays up
            log_.warning("live link: frame %d not built: %r", item[0], exc)
            return False
        try:
            self._sock.sendall(data)
        except OSError as exc:
            log_.warning("live link: send failed: %r", exc)
            self._disconnect()
            return False
        return True

    def _message(
        self,
        seq: int,
        row: dict,
        ego,
        frame: SensorFrame | None,
        twin: Mapping[str, Any] | None = None,
    ) -> bytes:
        fsd = None
        if self._fsd:
            from adas.viz.fsd_layers import from_row
            fsd = self._section("fsd", lambda: from_row(row, self._path), None)
        head = build_header(seq, row, ego, self._path, self._section, twin=twin, fsd=fsd)
        if twin is None:
            if head.get("ai_active"):
                self._ai_active = True
            elif self._ai_active:
                head.setdefault("ai_objects", [])
                head["ai_active"] = True
        if self._road_due or seq % ROAD_EVERY == 0:
            head["road"] = [p.tolist() for p in boundary_polylines(self._path)]
            head["route_xy"] = self._section("route_xy", lambda: _route_xy(self._path), [])
            head["route_len_m"] = float(self._path.length)
            self._road_due = False
        blobs = []
        if frame is not None:
            img = draw_overlay(Image.fromarray(frame.rgb), self._K, frame.cam_to_world, row,
                               self._path, frame.ground_z)
            jpg = io.BytesIO()
            img.save(jpg, "JPEG", quality=JPEG_QUALITY)
            blobs = [("cam", jpg.getvalue()),
                     ("lidar", np.ascontiguousarray(frame.lidar, np.float32).tobytes())]
            head["lidar_to_world"] = frame.lidar_to_world.tolist()
        return pack(head, blobs)


class LiveSession:
    """Rig + sender for one run. Nothing here may stop or change the drive."""

    def __init__(self, rig: SensorRig, sender: LiveSender) -> None:
        self.rig, self.sender, self._k, self._misses = rig, sender, 0, 0

    def step(self, sess, rows: dict, twin: Mapping[str, Any] | None = None) -> None:
        try:
            frame = None
            if self._k > 0 and self._misses < MAX_MISSES:                     # iteration 0 predates the sensors' first frame
                frame = self.rig.take(sess.world.get_snapshot().frame)
                self._misses = 0 if frame is not None else self._misses + 1
                if frame is None:
                    log_.warning("live link: no sensor frame at iteration %d (%d/%d, then the "
                                 "run continues without images)", self._k, self._misses, MAX_MISSES)
            tf = sess.vehicle.get_transform()
            ego = (tf.location.x, tf.location.y, tf.location.z, np.radians(tf.rotation.yaw))
            row = {k: v[-1] for k, v in rows.items()}
            if twin is None:
                self.sender.submit(row, ego, frame)
            else:
                self.sender.submit(row, ego, frame, twin=twin)
        except Exception as exc:
            log_.warning("live link: step failed: %r", exc)
        self._k += 1

    def close(self) -> None:
        try:
            errors = self.rig.close()
            if errors:
                log_.warning("CARLA sensor cleanup: %s", "; ".join(errors))
        except Exception as exc:
            log_.warning("live link: rig close failed: %r", exc)
        try:
            sent, dropped = self.sender.close()
            log_.info("live link: %d sent, %d dropped", sent, dropped)
        except Exception as exc:
            log_.warning("live link: sender close failed: %r", exc)


def start_live(sess, target: str, path: Path, dt: float,
               rig: SensorRig | None = None, fsd: bool = False) -> LiveSession | None:
    """--live HOST[:PORT]. A failure here is logged and the run goes on without the link."""
    host, _, port = target.partition(":")
    shared = rig is not None                        # the owner of a shared rig also closes it
    try:
        cfg = SensorConfig(dt=dt)
        rig = rig or SensorRig(sess, cfg)
        return LiveSession(rig, LiveSender(host, int(port or DEFAULT_PORT), path, cfg, fsd))
    except Exception as exc:
        log_.warning("live link disabled: %r", exc)
        if rig is not None and not shared:
            rig.close()
        return None
