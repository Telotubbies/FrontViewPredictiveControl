from dataclasses import replace

from adas.core.types import ActuatorCmd
from adas.safety.rss import RssObject, RssParams, d_lat_min, d_lon_min, proper_response


def _cmd(a=1.0, d=0.1):
    import dataclasses
    f = {x.name for x in dataclasses.fields(ActuatorCmd)}
    kw = dict(delta=d, accel=a)
    for n in f - set(kw):
        kw[n] = False if n in ("hazard", "hand_brake") else ("" if n == "indicator" else 0.0)
    return ActuatorCmd(**kw)


def test_d_lon_paper_value():
    # follower and leader both 20 m/s, rho=0.5, a=2.5, b_min=4, b_max=8
    d = d_lon_min(20.0, 20.0)
    assert 30.0 < d < 45.0
    assert d_lon_min(0.0, 0.0) < 2.0
    assert d_lon_min(10.0, 20.0) < d_lon_min(10.0, 0.0)


def test_lon_unsafe_brakes_and_safe_passes():
    near = RssObject(s_rear=8.0, l=0.0, v=5.0, length=4.5, width=1.9)
    r = proper_response(_cmd(a=1.0), 0.0, 0.0, 1.9, 15.0, [near])
    assert r.lon_unsafe and r.cmd.accel <= -4.0
    far = replace(near, s_rear=150.0)
    r2 = proper_response(_cmd(a=1.0), 0.0, 0.0, 1.9, 15.0, [far])
    assert not r2.lon_unsafe and r2.cmd.accel == 1.0


def test_lateral_blocks_steering_towards_object():
    side = RssObject(s_rear=-2.0, l=2.2, v=15.0, length=4.5, width=1.9, v_l=0.0)
    r = proper_response(_cmd(d=0.1), 0.0, 0.0, 1.9, 15.0, [side])
    assert r.lat_unsafe_right and r.cmd.delta <= 0.0
    assert d_lat_min(0.0, 0.0) >= RssParams().mu


def test_d_lat_object_moving_towards_needs_more_gap():
    static = d_lat_min(0.0, 0.0)
    assert d_lat_min(0.0, 1.0) > static + 0.5          # object swerving towards ego
    assert RssParams().mu <= d_lat_min(0.0, -1.0) < static  # moving away: smaller, never below mu
    assert d_lat_min(1.0, 1.0) > d_lat_min(1.0, 0.0)
