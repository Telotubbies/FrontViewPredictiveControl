#!/usr/bin/env python3
"""PC B side of the live view: TCP stream from run_carla --live -> ROS 2 topics for RViz.

Runs with the system python3 (numpy, Pillow, rclpy only). No adas import.

Environment (every command, also RViz):
  export ROS_DOMAIN_ID=42 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST FASTDDS_BUILTIN_TRANSPORTS=UDPv4
  source /opt/ros/jazzy/setup.bash

Start:   python3 live_node.py [--bind 127.0.0.1] [--port 5600]
Record:  python3 live_node.py --record /tmp/fvpc_run.bin     (raw stream, refuses an existing file,
         stops below 20 GB free)
Play:    python3 live_node.py --play /tmp/fvpc_run.bin       (replays at the recorded t)
RViz:    ./start_rviz.sh   (fixed frame map; layout adas.rviz next to it)
Check:   python3 live_node.py --self-check

Message: 4-byte big-endian header length, UTF-8 JSON header, then blobs listed in header["blobs"]
as [[name, nbytes], ...] ("cam" JPEG, "lidar" float32 (n,4)). CARLA frame in, ROS frame out:
y and yaw negated, 4x4 as S @ M @ S with S = diag(1,-1,1,1). Yaw is taken as radians.
Topics: /tf, /adas/{road,ego,actors} (MarkerArray), /adas/lidar (PointCloud2),
/adas/plan (MarkerArray: path band, distance rings, CIPV fence), /adas/traffic (stop line, traffic light,
STOP fence, stop signs), /adas/ai_objects (Dreamview-style AI obstacles, or "AI PERCEPTION: NO DATA"),
/adas/camera/overlay (Image rgb8), /adas/actors (simulator truth, grey outline, only with --truth),
/adas/gauge_{acc,speed}, /adas/game (Image rgb8),
/adas/{hud,rules,trends,params,events} (Image rgb8 panels drawn by panels.py: HUD 10 Hz, the rest 5 Hz),
/adas/num/<col> (Float64), /adas/str/<col> (String). NaN stays NaN on the topics; the table shows "-".
"""
import collections
import io
import json
import math
import os
import queue
import re
import shutil
import socket
import struct
import sys
import threading
import time

import numpy as np

MAX_HEADER = 1 << 20
MAX_BLOBS = 32 << 20
MIN_FREE = 20 << 30
MAX_COLUMNS = 200
HUD_HZ, SLOW_HZ = 10.0, 5.0
LANE_COLOR, LINE_COLOR = (0.14, 0.14, 0.14), (0.92, 0.92, 0.92)
GAUGE_ACC, GAUGE_SPEED = ("Acceleration", "m/s^2", -4.0, 4.0), ("Speed", "m/s", 0.0, 40.0)  # PROPOSED ranges
SENSOR_HEIGHT_M = 2.0  # PROPOSED: lidar above the ground when lidar_to_world is missing
CLIENT_TIMEOUT_S = 5.0
S = np.diag([1.0, -1.0, 1.0, 1.0])


def pack(header, blobs):
    h = dict(header, blobs=[[n, len(b)] for n, b in blobs])
    j = json.dumps(h).encode()
    return struct.pack(">I", len(j)) + j + b"".join(b for _, b in blobs)


def read_msg(rd):
    """rd(n) -> exactly n bytes or b'' at a clean end. Returns (header, {name: bytes}, raw) or None."""
    head = rd(4)
    if not head:
        return None
    if len(head) != 4:
        raise ValueError("short length prefix")
    (n,) = struct.unpack(">I", head)
    if n > MAX_HEADER:
        raise ValueError("header too large")
    jb = rd(n)
    if len(jb) != n:
        raise ValueError("short header")
    h = json.loads(jb.decode("utf-8"))
    spec = h.get("blobs", []) if isinstance(h, dict) else None
    if not isinstance(spec, list):
        raise ValueError("bad header")
    sizes = [int(s[1]) for s in spec]
    if any(s < 0 for s in sizes) or sum(sizes) > MAX_BLOBS:
        raise ValueError("bad blob sizes")
    blobs, raw = {}, [head, jb]
    for (name, _), size in zip(spec, sizes):
        b = rd(size) if size else b""
        if len(b) != size:
            raise ValueError("short blob")
        blobs[str(name)] = b
        raw.append(b)
    return h, blobs, b"".join(raw)


def _quat_z(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def _quat_m(m):
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1) * 2
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4)
    i = int(np.argmax(np.diag(m[:3, :3])))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
    q = [0.0] * 4
    q[i] = s / 4
    q[j] = (m[j, i] + m[i, j]) / s
    q[k] = (m[k, i] + m[i, k]) / s
    q[3] = (m[k, j] - m[j, k]) / s
    return tuple(q)


STOP_RED, STOP_LEAD_M = (1.0, 0.1, 0.1), 3.0


def band_tail_colors(colors, dists, stop_dist):
    """Per-vertex (r,g,b,a) with the part from STOP_LEAD_M before stop_dist (m ahead) on turned red, alpha kept."""
    if stop_dist is None:
        return list(colors)
    return [(*STOP_RED, c[3]) if d >= stop_dist - STOP_LEAD_M else c for c, d in zip(colors, dists)]


def overlay_text(values):
    """Steering, speed and limit as three lines; a missing value is '-'."""
    def num(k):
        v = values.get(k)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
    d = num("delta") if num("delta") is not None else num("delta_cmd")
    v, lim = num("v"), num("v_limit")
    return (f"{'-' if d is None else format(math.degrees(d), '.1f')} deg\n"
            f"{'-' if v is None else format(v * 3.6, '.1f')} km/h\n"
            f"limit {'-' if lim is None else format(lim * 3.6, '.0f')} km/h")


def _fmt(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{v:.3f}" if math.isfinite(v) else "-"
    return "-" if v is None else str(v)


from geometry_msgs.msg import Point, TransformStamped  # noqa: E402
from rclpy.node import Node  # noqa: E402  (ROS must be sourced)
from rclpy.qos import QoSProfile  # noqa: E402
from sensor_msgs.msg import Image, PointCloud2, PointField  # noqa: E402
from std_msgs.msg import ColorRGBA, Float64, String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fsd_scene  # noqa: E402
import hud_gauges  # noqa: E402
import panels  # noqa: E402  (sibling file; no adas package import)
import scene3d  # noqa: E402
import sound  # noqa: E402
import twin_panels  # noqa: E402

KIND = {"cube": Marker.CUBE, "cyl": Marker.CYLINDER, "sphere": Marker.SPHERE, "arrow": Marker.ARROW,
        "text": Marker.TEXT_VIEW_FACING, "line": Marker.LINE_STRIP, "lines": Marker.LINE_LIST,
        "tris": Marker.TRIANGLE_LIST, "points": Marker.POINTS}


class LiveNode(Node):
    """host=None: no server (play mode). port 0 picks a free port (self-check)."""

    def __init__(self, host, port, record=None, mute=True, truth=False):
        super().__init__("adas_live")
        self.truth = truth     # draw simulator truth on /adas/actors; never a stand-in for the AI
        self.last_rx = None    # monotonic time of the last message, for NO SIGNAL
        self.sound = None if mute else sound.Player(self.get_logger().warning)
        q = QoSProfile(depth=10)
        self.pub = {n: self.create_publisher(t, "/adas/" + n, q) for n, t in
                    [("road", MarkerArray), ("ego", MarkerArray), ("actors", MarkerArray),
                     ("ai_objects", MarkerArray), ("fsd", MarkerArray), ("plan", MarkerArray), ("traffic", MarkerArray), ("overlay", MarkerArray),
                     ("lidar", PointCloud2), ("gauge_acc", Image), ("gauge_speed", Image), ("game", Image),
                     ("camera/overlay", Image), ("hud", Image), ("rules", Image),
                     ("trends", Image), ("params", Image), ("events", Image),
                     ("can_ecu", Image), ("perception_cmp", Image), ("route_map", Image)]}
        self.tf = self.create_publisher(TFMessage, "/tf", q)
        self.cols = {}
        self.tracker = scene3d.ObjectTracker()   # AI object velocities
        self.road = []
        self.road_msg = None   # cached lane surface + boundaries, rebuilt when the road changes
        self.route_xy = []     # cached full A->B route polyline in ROS frame
        self.route_len_m = 0.0
        self.received = self.bad_clients = 0
        self.live = {}         # topic -> {(ns, id)} of the markers last sent, to delete the ones gone
        self.last_t = {}       # throttle name -> header t of the last publish
        self.prev = None       # previous header, for event_step
        self.events = collections.deque(maxlen=12)   # newest first
        self.stale_sent = 0.0
        self.history = collections.deque(maxlen=200)  # value rows for the trends, 5 Hz
        self.q = queue.Queue(maxsize=64)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.rec = open(record, "xb") if record else None
        self.srv = None
        if host is not None:
            self.srv = socket.create_server((host, port))
            self.srv.settimeout(0.2)
            self.port = self.srv.getsockname()[1]
            threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self.stop.is_set():
            try:
                c, _ = self.srv.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=self._client, args=(c,), daemon=True).start()

    def _client(self, c):
        c.settimeout(CLIENT_TIMEOUT_S)
        f = c.makefile("rb")
        try:
            while not self.stop.is_set():
                m = read_msg(f.read)
                if m is None:
                    break
                self._record(m[2])
                while not self.stop.is_set():
                    try:
                        self.q.put(m[:2], timeout=0.2)
                        break
                    except queue.Full:
                        pass
        except Exception as e:  # malformed or dead client: drop it
            self.bad_clients += 1
            self.get_logger().error(f"client dropped: {e!r}")
        finally:
            f.close()
            c.close()

    def _record(self, raw):
        with self.lock:
            if self.rec is None:
                return
            if shutil.disk_usage(self.rec.name).free < MIN_FREE:
                self.get_logger().error("below 20 GB free: recording stopped")
                self.rec.close()
                self.rec = None
                return
            self.rec.write(raw)
            self.rec.flush()

    def stop_record(self):
        with self.lock:
            if self.rec:
                self.rec.close()
                self.rec = None

    def pump(self):
        while True:
            try:
                h, blobs = self.q.get_nowait()
            except queue.Empty:
                return
            try:
                self.last_rx = time.monotonic()
                self.publish(h, blobs)
                self.received += 1
            except Exception as e:  # one bad message must not stop the node
                self.get_logger().error(f"message skipped: {e!r}")

    def tick_stale(self):
        """No message for STALE_S: show NO SIGNAL on the HUD (once per second)."""
        now = time.monotonic()
        if panels.is_stale(self.last_rx, now) and now - self.stale_sent >= 1.0:
            self.stale_sent = now
            self.pub["hud"].publish(_image(panels.draw_hud({}, stale=True), self.get_clock().now().to_msg()))

    def close(self):
        self.stop.set()
        if self.sound:
            self.sound.close()
        self.stop_record()
        if self.srv:
            self.srv.close()
        self.destroy_node()

    # -- publishing ------------------------------------------------------------------------
    def publish(self, h, blobs):
        if self.sound:
            self.sound.set(h.get("tone"))  # a missing key is silence
        now = self.get_clock().now().to_msg()
        x, y, z, yaw = (float(v) for v in h["ego"])
        y, yaw = -y, -yaw
        tfs = [self._tf(now, "map", "base_link", (x, y, z), _quat_z(yaw))]
        l2w = h.get("lidar_to_world")
        if l2w is not None:
            m = S @ np.array(l2w, float).reshape(4, 4) @ S
            tfs.append(self._tf(now, "map", "lidar", m[:3, 3], _quat_m(m)))
        self.tf.publish(TFMessage(transforms=tfs))
        if h.get("road"):
            self.road, self.road_msg = h["road"], None
        if h.get("route_xy"):
            self.route_xy = [(float(p[0]), -float(p[1])) for p in h["route_xy"]
                             if isinstance(p, (list, tuple)) and len(p) >= 2]
        rl = h.get("route_len_m")
        if isinstance(rl, (int, float)) and not isinstance(rl, bool) and math.isfinite(rl):
            self.route_len_m = float(rl)
        if self._due("road", h.get("t"), SLOW_HZ):
            if self.road_msg is None:
                self.road_msg = self._road(now, z)
            self._send("road", MarkerArray(markers=list(self.road_msg.markers)))
        self._send("ego", self._specs(scene3d.ego_specs((x, y, z, yaw), h.get("values")), now))
        self._scene(h, now, (x, y, z, yaw))
        self._values(h.get("values") or {}, now, (x, y, z))
        self._panels(h, now, (x, y, z, yaw))
        if "lidar" in blobs:
            self._lidar(blobs["lidar"], now, m[2, 3] - z if l2w is not None else SENSOR_HEIGHT_M)
        if "cam" in blobs:
            self._camera(blobs["cam"], now)

    @staticmethod
    def _tf(stamp, parent, child, p, q):
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in p)
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = (float(v) for v in q)
        return t

    @staticmethod
    def _marker(ns, i, mtype, stamp, rgb, alpha=1.0):
        m = Marker()
        m.header.frame_id, m.header.stamp, m.ns, m.id, m.type = "map", stamp, ns, i, mtype
        m.color = ColorRGBA(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=alpha)
        m.pose.orientation.w = 1.0
        return m

    def _lines(self, ns, polys, stamp, rgb, z, closed):
        # shortcut: 2D polylines drawn flat at the ego height, send map heights when slopes matter
        out = MarkerArray()
        for i, poly in enumerate(polys):
            m = self._marker(ns, i, Marker.LINE_STRIP, stamp, rgb)
            m.scale.x = 0.15
            pts = [Point(x=float(p[0]), y=-float(p[1]), z=float(p[2]) if len(p) > 2 else z) for p in poly]
            m.points = pts + pts[:1] if closed and pts else pts
            out.markers.append(m)
        return out

    def _send(self, name, arr):
        """Publish arr and add DELETE for every marker the last message of this topic had and this lacks."""
        ids = {(m.ns, m.id) for m in arr.markers}
        for ns, i in self.live.get(name, set()) - ids:
            m = Marker()
            m.ns, m.id, m.action = ns, i, Marker.DELETE
            arr.markers.append(m)
        self.live[name] = ids
        self.pub[name].publish(arr)

    def _due(self, name, t, hz):
        """True when header time t is at least 1/hz after the last True (always for the first, a missing
        t, or a t that went back, as when a recording restarts)."""
        due, self.last_t[name] = panels.rate_due(self.last_t.get(name), t, hz)
        return due

    def _road(self, now, z):
        """Lane surface between the first two polylines, white boundaries, other polylines thin grey."""
        # shortcut: drawn at the first ego height; use map heights when the road has slopes
        arr = self._lines("road", self.road, now, LINE_COLOR, z + 0.06, closed=False)
        for k, m in enumerate(arr.markers):
            m.scale.x = 0.12 if k < 2 else 0.06   # thin white lines, like the reference
            if k >= 2:
                m.color = ColorRGBA(r=0.7, g=0.7, b=0.7, a=1.0)
        if len(self.road) >= 2:
            n = min(len(self.road[0]), len(self.road[1]))
            a, b = (np.array([(q[0], -q[1]) for q in poly[:n]], float) for poly in self.road[:2])
            if n >= 2:
                arr.markers += self._specs([scene3d.ribbon_spec("surface", 0, LANE_COLOR, a, b, z - 0.02)], now).markers
        return arr

    def _from_spec(self, sp, now):
        """Marker from a scene3d spec."""
        m = self._marker(sp["ns"], sp["id"], KIND[sp["type"]], now, sp["rgb"], sp["alpha"])
        m.scale.x, m.scale.y, m.scale.z = sp["scale"]
        if "pos" in sp:
            m.pose.position.x, m.pose.position.y, m.pose.position.z = sp["pos"]
        if "quat" in sp:
            o = m.pose.orientation
            o.x, o.y, o.z, o.w = sp["quat"]
        m.points = [Point(x=a, y=b, z=c) for a, b, c in sp.get("points", ())]
        if sp.get("closed") and m.points:
            m.points.append(m.points[0])
        m.colors = [ColorRGBA(r=r, g=g, b=b, a=a) for r, g, b, a in sp.get("colors", ())]
        m.text = sp.get("text", "")
        return m

    def _specs(self, specs, now):
        return MarkerArray(markers=[self._from_spec(sp, now) for sp in specs])

    def _scene(self, h, now, ego):
        """Band, rings, CIPV fence on /adas/plan; light, STOP fence, signs on /adas/traffic; AI objects on
        /adas/ai_objects; simulator truth on /adas/actors only with --truth."""
        z = ego[2]
        self._send("actors", self._specs(scene3d.truth_specs(h, z, self.truth), now))
        ai_h = dict(h, ai_objects=[]) if h.get("ai_active") and "ai_objects" not in h else h
        ai, cipv = scene3d.ai_specs(ai_h, ego, self.tracker)
        plan = scene3d.plan_specs(h, ego, z)
        self._red_tail(h, plan)
        self._send("plan", self._specs(plan + scene3d.cipv_fence_specs(h, ego, cipv), now))
        self._overlay(h, now, ego)
        self._send("traffic", self._specs(scene3d.signal_specs(h, ego) + scene3d.sign_specs(h, z), now))
        self._send("ai_objects", self._specs(ai, now))
        if "fsd" in h or self.live.get("fsd"):      # opt-in layers; a stream without them publishes nothing
            self._send("fsd", self._specs(fsd_scene.fsd_specs(h, ego), now))

    @staticmethod
    def _red_tail(h, plan):
        """Turn the band's last metres red when a red light's stop line is ahead (edits the spec in place)."""
        sig, values, a = h.get("signal"), h.get("values") or {}, scene3d.path_ahead(h)
        stop, s0 = values.get("sig_stop"), values.get("s")
        if a is None or not isinstance(sig, dict) or sig.get("color") != "RED" or not (scene3d._num(stop) and scene3d._num(s0)):
            return
        d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]
        seg = np.repeat(d[:-1], 3)    # ribbon_spec: two blocks of 3 vertices per segment
        for sp in plan:
            if sp["ns"] == "band" and "colors" in sp:
                sp["colors"] = band_tail_colors(sp["colors"], np.r_[seg, seg], stop - s0)

    def _overlay(self, h, now, ego):
        """Speed/limit (behind ego at local x=-3.5, y=0, z=2.2) and steering separated to avoid 3D text overlap."""
        values = h.get("values") or {}

        def num(k):
            v = values.get(k)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None

        d = num("delta") if num("delta") is not None else num("delta_cmd")
        v, lim = num("v"), num("v_limit")
        c, s = math.cos(ego[3]), math.sin(ego[3])

        def at(fwd, left, up):
            return (ego[0] + fwd * c - left * s, ego[1] + fwd * s + left * c, ego[2] + up)

        speed_txt = (f"{'-' if v is None else format(v * 3.6, '.1f')} km/h\n"
                     f"limit {'-' if lim is None else format(lim * 3.6, '.0f')} km/h")
        steer_txt = f"steer {'-' if d is None else format(math.degrees(d), '.1f')} deg"
        col = (90 / 255, 200 / 255, 230 / 255)
        specs = [
            scene3d._text("overlay", 0, at(-3.5, 0.0, 2.2), 0.75, speed_txt, col),
            scene3d._text("overlay", 1, at(-3.5, 2.5, 2.2), 0.65, steer_txt, col),
        ]
        self._send("overlay", self._specs(specs, now))

    def _panels(self, h, now, ego=None):
        for line in panels.event_step(self.prev, h):
            self.events.appendleft(line)
        self.prev = h
        t, values = h.get("t"), h.get("values") or {}
        safe = panels.safe_draw
        if self._due("hud", t, HUD_HZ):
            self.pub["hud"].publish(_image(safe(panels.draw_hud, h, panels.HUD_SIZE), now))
            self.pub["rules"].publish(_image(safe(panels.draw_rules, h, panels.RULES_SIZE), now))
            for name, spec, key in (("gauge_acc", GAUGE_ACC, "a"), ("gauge_speed", GAUGE_SPEED, "v")):
                v = values.get(key)
                self.pub[name].publish(_image(hud_gauges.draw_gauge(spec[0], v, *spec[1:]), now))
            self.pub["game"].publish(_image(safe(panels.draw_game, h, panels.GAME_SIZE), now))
        if self._due("slow", t, SLOW_HZ):
            self.history.append(dict(values, t=float(t)) if isinstance(t, (int, float)) else values)
            self.pub["trends"].publish(_image(safe(panels.draw_trends, list(self.history), panels.TRENDS_SIZE), now))
            self.pub["events"].publish(_image(safe(panels.draw_events, list(self.events), panels.EVENTS_SIZE), now))
            self.pub["can_ecu"].publish(_image(twin_panels.draw_can_ecu(h), now))
            self.pub["perception_cmp"].publish(_image(twin_panels.draw_perception_cmp(h), now))
            if hasattr(panels, "render_route_map"):
                ego_xy = (ego[0], ego[1]) if ego is not None else None
                ego_yaw = ego[3] if ego is not None else 0.0
                v_ego = float(values["v"]) if isinstance(values.get("v"), (int, float)) and not isinstance(values.get("v"), bool) and math.isfinite(values["v"]) else 0.0
                s_prog = float(values["s"]) if isinstance(values.get("s"), (int, float)) and not isinstance(values.get("s"), bool) and math.isfinite(values["s"]) else 0.0
                rm = panels.render_route_map(self.route_xy, ego_xy, ego_yaw, v_ego, s_prog, self.route_len_m)
                self.pub["route_map"].publish(_image(rm, now))
        if self._due("table", t, panels.TABLE_HZ):
            self.pub["params"].publish(_image(safe(panels.draw_table, values, panels.TABLE_SIZE), now))

    def _values(self, values, now, xyz):
        items = list(values.items())[:MAX_COLUMNS]
        for name, v in items:
            key = re.sub(r"\W", "_", str(name))
            numeric = v is None or isinstance(v, (int, float))
            kind, typ = ("num", Float64) if numeric else ("str", String)
            if (kind, key) not in self.cols:
                self.cols[(kind, key)] = self.create_publisher(typ, f"/adas/{kind}/{key}", 10)
            self.cols[(kind, key)].publish(
                typ(data=float("nan") if v is None else float(v)) if numeric else typ(data=str(v)))

    def _lidar(self, b, now, sensor_h=SENSOR_HEIGHT_M):
        """Points (x, y, z, intensity, rgb) coloured by height above the ground, ROS frame."""
        if len(b) % 16:
            raise ValueError("lidar blob is not float32 (n,4)")
        a = np.frombuffer(b, np.float32).reshape(-1, 4).copy()
        a[:, 1] = -a[:, 1]
        out = np.empty((len(a), 5), np.float32)
        out[:, :4] = a
        out[:, 4] = scene3d.pack_rgb(scene3d.height_rgb(a[:, 2] + sensor_h))
        m = PointCloud2()
        m.header.frame_id, m.header.stamp = "lidar", now
        m.height, m.width, m.point_step = 1, len(a), 20
        m.row_step = 20 * len(a)
        m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                    for i, n in enumerate(("x", "y", "z", "intensity", "rgb"))]
        m.is_dense = bool(np.isfinite(a).all())
        m.data = out.tobytes()
        self.pub["lidar"].publish(m)

    def _camera(self, b, now):
        from PIL import Image as PILImage
        self.pub["camera/overlay"].publish(_image(PILImage.open(io.BytesIO(b)).convert("RGB"), now))


def _image(im, stamp):
    if isinstance(im, np.ndarray):
        from PIL import Image as PILImage
        im = PILImage.fromarray(im, mode="RGB")
    m = Image()
    m.header.frame_id, m.header.stamp = "map", stamp
    m.width, m.height, m.encoding, m.step = im.width, im.height, "rgb8", 3 * im.width
    m.data = im.tobytes()
    return m


def play(node, path):
    """Replay a recording at its recorded t, then return."""
    t0 = w0 = None
    with open(path, "rb") as f:
        while True:
            m = read_msg(f.read)
            if m is None:
                return
            raw_t = m[0].get("t")
            t = float(raw_t) if raw_t is not None else 0.0
            t0 = t if t0 is None else t0
            w0 = time.time() if w0 is None else w0
            time.sleep(max(0.0, w0 + (t - t0) - time.time()))
            node.publish(m[0], m[1])
            node.received += 1


def _jpeg(color):
    import io

    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (8, 6), color).save(b, "JPEG")
    return b.getvalue()


def _send(port, data):
    import socket
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(data)
        s.shutdown(socket.SHUT_WR)
        s.settimeout(2)
        try:
            s.recv(1)  # returns when the node closes (bad client) or EOF
        except OSError:
            pass


def self_check():
    import math
    import os
    import struct
    import tempfile
    import threading

    import numpy as np
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import Image, PointCloud2
    from std_msgs.msg import Float64
    from visualization_msgs.msg import Marker, MarkerArray

    rclpy.init()
    rec = os.path.join(tempfile.mkdtemp(prefix="fvpc_sc_"), "rec.bin")
    node = LiveNode("127.0.0.1", 0, rec, truth=True)
    sub = Node("adas_selfcheck_sub")
    names = ("ego", "v", "gap", "road", "act", "plan", "pc", "img", "hud", "rules", "trends", "txt", "events", "traffic", "ai", "acc", "spd", "game", "route_map")
    got = {n: [] for n in names}
    sub.create_subscription(Float64, "/adas/num/v", lambda m: got["v"].append(m.data), 50)
    sub.create_subscription(Float64, "/adas/num/gap", lambda m: got["gap"].append(m.data), 50)
    sub.create_subscription(MarkerArray, "/adas/actors", lambda m: got["act"].append(m), 50)
    sub.create_subscription(MarkerArray, "/adas/road", got["road"].append, 50)
    sub.create_subscription(MarkerArray, "/adas/ego", got["ego"].append, 50)
    sub.create_subscription(MarkerArray, "/adas/plan", lambda m: got["plan"].append(m), 50)
    sub.create_subscription(MarkerArray, "/adas/traffic", lambda m: got["traffic"].append(m), 50)
    sub.create_subscription(MarkerArray, "/adas/ai_objects", lambda m: got["ai"].append(m), 50)
    got["fsd"] = []
    sub.create_subscription(MarkerArray, "/adas/fsd", got["fsd"].append, 50)
    sub.create_subscription(PointCloud2, "/adas/lidar", lambda m: got["pc"].append(m), 50)
    for key, topic in (("img", "camera/overlay"), ("hud", "hud"), ("rules", "rules"), ("trends", "trends"),
                       ("txt", "params"), ("events", "events"), ("acc", "gauge_acc"),
                       ("spd", "gauge_speed"), ("game", "game"), ("route_map", "route_map")):
        sub.create_subscription(Image, "/adas/" + topic, got[key].append, 50)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    ex.add_node(sub)

    def spin_until(cond, secs=5.0):  # topics arrive independently: wait for each topic asserted below
        end = time.time() + secs
        while time.time() < end and not cond():
            ex.spin_once(timeout_sec=0.02)
            node.pump()
        return cond()

    pts = np.array([[1, 1, 0, .5], [2, -1, 0, .5]], np.float32).tobytes()
    eye = [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 2], [0, 0, 0, 1]]
    box = [[20, 3], [24, 3], [24, 5], [20, 5]]
    nan = float("nan")
    h1 = {"seq": 0, "t": 0.0, "ego": [10, 2, 0, 0.5], "actors": [box], "road": [[[0, 0], [10, 0]], [[0, 3], [10, 3]]],
          "values": {"v": 5.0, "gap": nan, "mode": "cruise", "state": "ENGAGED"}, "lidar_to_world": eye,
          "rules": [["SPEED LIMIT", "OK", "5 of 50 km/h"]], "cluster": [["Keeping lane", [76, 195, 138]]],
          "objects": [{"id": 1, "box": box, "speed": 3.0, "lead": True, "vru": False}],
          "ai_objects": [{"id": 1, "x": 22.0, "y": 4.0, "length": 4.0, "width": 1.8, "cls": "vehicle"}],
          "path_ahead": [[10, 2], [12, 2], [14, 2]],
          "route_xy": [[0, 2], [10, 2], [25, 2], [40, 6]], "route_len_m": 42.0,
          "signal": {"color": "RED", "gap": 12.0, "id": 5, "cam_color": "RED", "stop_line": [[22, 0.5], [22, 4.0]]},
          "fsd": {"banner": {"state": "ENGAGED", "text": "Yielding to pedestrian"}, "occ": {"res": 0.5, "cells": [[20, 3]]},
                  "lanes": [[[10, 0], [20, 0]]], "traj": [[10, 2, 5.0], [14, 2, 8.0]],
                  "pred": [{"id": 1, "modes": [{"p": 0.7, "pts": [[20, 3], [22, 3]]}, {"p": 0.3, "pts": [[20, 3], [22, 4]]}]}]}}
    m1 = pack(h1, [("cam", _jpeg((255, 0, 0))), ("lidar", pts)])
    h2 = {"seq": 1, "t": 0.25, "ego": [10.2, 2, 0, 0.5], "actors": [], "objects": [], "signal": None,
          "values": {"v": 6.0, "gap": nan, "mode": "cruise", "state": "ENGAGED"}, "lidar_to_world": None}
    m2 = pack(h2, [])
    m3 = pack(dict(h2, seq=2, t=0.5, ego=[10.4, 2, 0, 0.5], values=dict(h2["values"], state="MRM")), [])
    port = node.port
    _send(port, m1 + m2)
    assert spin_until(lambda: len(got["gap"]) >= 2), f"first client: {got['v']}"
    _send(port, struct.pack(">I", 2_000_000) + b"junk")  # header over the 1 MB limit
    assert spin_until(lambda: node.bad_clients == 1), "malformed client not counted"
    _send(port, m3)  # node must still serve new clients
    def done():
        return (all(len(got[n]) >= 3 for n in ("gap", "act", "plan", "traffic", "ai", "acc", "game", "hud", "rules", "trends", "events", "route_map"))
                and len(got["txt"]) >= 2)
    assert spin_until(done), f"after bad client: { {n: len(g) for n, g in got.items()} }"

    assert got["v"] == [5.0, 6.0, 6.0], got["v"]
    assert len(got["gap"]) == 3 and all(math.isnan(g) for g in got["gap"]), got["gap"]
    assert len(got["img"]) == 1 and (got["img"][0].width, got["img"][0].height) == (8, 6)
    assert len(got["pc"]) == 1, "frames without lidar must not publish a cloud"
    xyz = np.frombuffer(bytes(got["pc"][0].data), np.float32).reshape(-1, 5)
    assert xyz[0, 1] == -1.0 and xyz[1, 1] == 1.0, xyz  # y flipped
    assert got["pc"][0].point_step == 20 and got["pc"][0].fields[4].name == "rgb"
    assert xyz[:, 4].view(np.uint32)[0] == 0xFFFF00, "z=0 in a lidar 2 m above ground is 2 m high: yellow"
    sizes = {"hud": panels.HUD_SIZE, "rules": panels.RULES_SIZE, "trends": panels.TRENDS_SIZE,
             "txt": panels.TABLE_SIZE, "events": panels.EVENTS_SIZE, "acc": hud_gauges.GAUGE_SIZE,
             "spd": hud_gauges.GAUGE_SIZE, "game": panels.GAME_SIZE, "route_map": panels.ROUTE_MAP_SIZE}
    for n, size in sizes.items():
        assert all((m.width, m.height) == size for m in got[n]), (n, size)
        assert np.frombuffer(bytes(got[n][0].data), np.uint8).std() > 5, f"{n} panel is blank"
    assert len(got["hud"]) == 3, "t 0, 0.25, 0.5 are all due at 10 Hz and 5 Hz"
    assert len(got["txt"]) == 2, "the table is drawn at most 2 times per second: t 0 and 0.5"
    assert any("ENGAGED -> MRM" in e for e in node.events), list(node.events)
    first = got["act"][0].markers[0]
    assert first.type == Marker.LINE_STRIP and (first.points[0].x, first.points[0].y) == (20.0, -3.0), first.points[0]
    assert not any(m.ns == "actor_box" for m in got["act"][0].markers), "truth is an outline only"
    ai = [m for m in got["ai"][0].markers if m.ns == "ai_box"]
    assert len(ai) == 1 and ai[0].type == Marker.LINE_LIST and len(ai[0].points) == 24, "12-edge wireframe"
    assert (round(ai[0].color.r, 2), ai[0].color.g) == (0.0, 1.0), "VEHICLE green"
    assert [m.text.split("\n")[0] for m in got["ai"][0].markers if m.ns == "ai_label"][0].startswith("VEHICLE #1")
    wheels = [m for m in got["ego"][0].markers if m.ns == "ego_wheel"]
    assert len(wheels) == 4 and all(m.type == Marker.CYLINDER for m in wheels), "ego wheels"
    assert [m.text for m in got["ai"][1].markers if m.text] == ["AI PERCEPTION: NO DATA"], "no AI: no data, no truth"
    assert any(m.action == Marker.DELETE and m.ns == "ai_box" for m in got["ai"][1].markers)
    fm = [m for m in got["fsd"][0].markers if m.action == Marker.ADD]
    assert {m.ns for m in fm} == {"fsd_banner", "fsd_occ", "fsd_lane", "fsd_traj", "fsd_pred"}, fm
    assert [m.text for m in fm if m.ns == "fsd_banner"] == ["Yielding to pedestrian"]
    assert np.allclose(sorted(m.color.a for m in fm if m.ns == "fsd_pred"), [0.405, 0.745], atol=0.01), "alpha from mode prob"
    assert len([m for m in fm if m.ns == "fsd_traj"][0].colors) == 2, "speed ramp"
    assert len(got["fsd"]) == 2 and all(m.action == Marker.DELETE for m in got["fsd"][1].markers), "gone with the layer"
    assert {"band", "ring", "plan_centre"} <= {m.ns for m in got["plan"][0].markers}
    assert {m.ns for m in got["traffic"][0].markers} == {"stop", "signal", "fence", "fence_line", "fence_txt"}
    assert [m.text for m in got["traffic"][0].markers if m.ns == "fence_txt"] == ["STOP · RED 12.0 m"], "fence"
    assert sum(m.ns == "signal" for m in got["traffic"][0].markers) == 5, "pole, head, three lamps"
    assert all(m.action == Marker.DELETE for m in got["traffic"][1].markers), "no light: all gone"
    assert got["road"][0].markers[-1].type == Marker.TRIANGLE_LIST and len(got["road"][0].markers[-1].points) == 6
    assert len(got["road"]) == 3 and got["road"][1].markers[-1].ns == "surface", "road is republished at 5 Hz"
    assert [_fmt(v) for v in (nan, None, 5.0, True, "cruise")] == ["-", "-", "5.000", "True", "cruise"]
    assert [node._due("x", t, 5.0) for t in (0.0, 0.05, 0.25, 0.0)] == [True, False, True, True]
    assert node.received == 3 and node.bad_clients == 1
    assert open(rec, "rb").read() == m1 + m2 + m3, "record differs from the sent stream"

    node.stop_record()
    t = threading.Thread(target=play, args=(node, rec))
    t.start()
    assert spin_until(lambda: len(got["gap"]) >= 6 and len(got["img"]) >= 2), f"play: {got['v']}"
    t.join()
    assert got["v"] == [5.0, 6.0, 6.0] * 2 and len(got["img"]) == 2, "play differs from live"
    node.close()
    rclpy.shutdown()
    print("self-check ok")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5600)
    ap.add_argument("--record")
    ap.add_argument("--play")
    ap.add_argument("--mute", action="store_true", help="no warning sound")
    ap.add_argument("--truth", action="store_true", help="also draw simulator truth on /adas/actors (grey outline)")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        return self_check()
    import rclpy.executors
    rclpy.init()
    node = LiveNode(None if a.play else a.bind, a.port, a.record, a.mute, a.truth)
    try:
        if a.play:
            play(node, a.play)
        else:
            print(f"listening on {a.bind}:{node.port}", flush=True)
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.01)
                node.pump()
                node.tick_stale()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
