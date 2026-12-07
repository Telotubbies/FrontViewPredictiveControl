import json
import numpy as np
import pytest
from adas.perception import bench


def test_time_model_percentiles_and_warmup():
    calls = []
    s = bench.time_model(lambda f: calls.append(f), list(range(20)), warmup=5)
    assert len(calls) == 25
    assert set(s) == {"p50", "p95", "p99", "mean", "n"} and s["n"] == 20
    assert 0 <= s["p50"] <= s["p95"] <= s["p99"]


def test_time_model_empty_raises():
    with pytest.raises(ValueError):
        bench.time_model(lambda f: None, [])


def test_recall_range_and_radius():
    truth = [(10, 0), (20, 1), (60, 0)]  # 60 m is out of range
    pred = [(10.5, 0), (20, 3)]
    assert bench.detection_recall(pred, truth, max_range_m=40, match_radius_m=1.5) == 0.5
    assert bench.detection_recall([], [(100, 0)]) == 1.0  # nothing in range


def test_recall_one_to_one():
    assert bench.detection_recall([(10, 0)], [(10, 0), (10.2, 0)]) == 0.5


def test_absrel_masked():
    t = np.array([[10.0, 20.0, 0.0, 80.0]])
    p = np.array([[11.0, 20.0, 5.0, 40.0]])
    assert bench.depth_absrel(p, t, max_m=50) == pytest.approx(0.05)
    assert np.isnan(bench.depth_absrel(p, np.zeros_like(t)))


def test_fit_depth_scale():
    truth = np.array([5.0, 10.0, 20.0])
    assert bench.fit_depth_scale(truth / 3.0, truth) == pytest.approx(3.0)
    assert bench.fit_depth_scale(np.zeros(3), truth) == 1.0


def test_verdict():
    assert bench.BUDGET_MS["detect"] == 8 and bench.BUDGET_MS["total"] == 35
    base = {"accuracy": 0.8, "p99": 12.0}
    assert bench.verdict("depth", 10.0, 0.9, base, higher_better=True) == "replace"
    assert bench.verdict("depth", 13.0, 0.9, base, higher_better=True) == "keep_math"  # over budget
    assert bench.verdict("depth", 5.0, 0.7, base, higher_better=True) == "keep_math"
    base = {"accuracy": 0.1, "p99": 12.0}  # AbsRel: lower is better
    assert bench.verdict("depth", 10.0, 0.05, base, higher_better=False) == "replace"
    assert bench.verdict("depth", 10.0, 0.05, {"accuracy": 0.1, "p99": 3.0}, higher_better=False) == "keep_math"


def test_cli_writes_json(tmp_path):
    for i in range(3):
        np.save(tmp_path / f"{i}.npy", np.zeros((16, 16, 3), np.uint8))
    out = tmp_path / "o.json"
    bench.main(["--frames", str(tmp_path), "--model", "identity", "--warmup", "1", "--out", str(out)])
    assert json.loads(out.read_text())["model"] == "identity"
