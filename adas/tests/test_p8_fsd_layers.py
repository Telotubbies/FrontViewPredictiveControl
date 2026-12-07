"""P8 FSD layers: strict JSON, size cap, opt-in identity, banner covers the statechart."""
import json
import math


from adas.perception.occupancy import OccConfig, new_grid
from adas.road import tracks
from adas.supervisor.statechart import SupState
from adas.viz import fsd_layers as F
from adas.viz.live_link import build_header


def _path():
    return tracks.straight(300.0)


def _row(**kw):
    row = dict(t=1.0, s=10.0, e_y=0.0, v=8.0, v_target=12.0, state="ENGAGED",
               actors=((7, 30.0, 0.0, 4.5, 1.8, 3.0), (8, 25.0, 3.0, 0.6, 0.6, 1.4)))
    row.update(kw)
    return row


def test_banner_covers_every_state():
    for s in SupState:
        assert F.banner(s.value, {})["text"], s
    assert F.banner("BOGUS", {})["text"]


def test_banner_context():
    assert "pedestrian" in F.banner("ENGAGED", {"vru_ahead": True})["text"].lower()
    assert "red" in F.banner("ENGAGED", {"red": True})["text"].lower()


def test_strict_json_and_cap():
    fsd = F.from_row(_row(v=math.nan), _path())
    json.dumps(fsd, allow_nan=False)
    big = new_grid(OccConfig())
    big.logodds[:] = 5.0                      # every cell occupied
    occ = F.occupancy_layer(big)
    assert len(occ["cells"]) <= F.OCC_MAX_CELLS
    huge = {"occ": {"cells": [[0.0, 0.0]] * 100000}, "banner": {"text": "x"}}
    assert len(json.dumps(F.fit(huge))) <= F.FSD_MAX_BYTES


def test_from_row_layers():
    fsd = F.from_row(_row(), _path())
    assert fsd["occ"]["cells"] and fsd["lanes"] and fsd["traj"] and fsd["pred"]
    assert abs(sum(m["p"] for m in fsd["pred"][0]["modes"]) - 1.0) < 1e-9


def test_opt_in_identity():
    r, p = _row(), _path()
    base = build_header(1, r, (0, 0, 0, 0), p)
    assert build_header(1, r, (0, 0, 0, 0), p, fsd=None) == base and "fsd" not in base
    assert build_header(1, r, (0, 0, 0, 0), p, fsd={"banner": {"text": "x"}})["fsd"]
