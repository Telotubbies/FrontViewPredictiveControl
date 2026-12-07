"""viz.record CLI: exit codes and the files it leaves."""
from adas.sim.scenario import catalogue
from adas.viz import record


def test_unknown_name_is_refused_before_any_run(tmp_path):
    assert record.main(["no-such-scenario", "--out", str(tmp_path)]) == 2
    assert list(tmp_path.iterdir()) == []


def test_records_one_scenario_and_reports_a_failed_one(tmp_path, monkeypatch):
    name = min(catalogue(), key=lambda s: s.t_end).name
    assert record.main([name, "--out", str(tmp_path)]) == 0
    assert (tmp_path / f"{name}_s0.rrd").stat().st_size > 0
    assert (tmp_path / f"{name}_s0.wav").stat().st_size > 44

    def broken(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr(record, "run_scenario", broken)
    assert record.main([name, "--out", str(tmp_path)]) == 1
