# Flaky Tests Registry

> **Provenance:** Created per [SDLC.md](../process/SDLC.md) §7 ("Known-flaky tests are listed in `docs/process/FLAKY_TESTS.md` with owner and fix date"). Grounded in [test_record.py](../../adas/tests/test_record.py), [test_sound.py](../../adas/tests/test_sound.py), [test_mpc.py](../../adas/tests/test_mpc.py), [REQUIREMENTS_TRACE.md](../../adas/safety/docs/REQUIREMENTS_TRACE.md), and [2026-12-03-prioreye-overlay-math-rviz.md](../superpowers/plans/2026-12-03-prioreye-overlay-math-rviz.md).

## Policy

1. A test listed here may be retried or run isolated (single-worker) in local verification only when its failure mode matches the documented root cause.
2. Acceptance thresholds and timing budgets are **never** relaxed to make a flaky test pass ([SDLC.md](SDLC.md) §8).
3. Every entry must have an owner role ([SDLC.md](SDLC.md) §1), a mitigation, and a target fix date.

## Known Flaky Tests

| Test ID | File | Root Cause | Owner Role | Mitigation | Target Fix Date |
|---|---|---|---|---|---|
| `test_record` (`test_records_one_scenario_and_reports_a_failed_one`) | [adas/tests/test_record.py](../../adas/tests/test_record.py) | Runs `adas.viz.record.main` end-to-end on the shortest scenario (`s.t_end`) writing `.rrd` and `.wav` files to `tmp_path`; sensitive to disk I/O and CPU contention under parallel `pytest` workers. | `QA reviewer` | Re-run `pytest adas/tests/test_record.py -v` isolated without `-n auto`; mock heavy sim/recording I/O in unit scope and keep end-to-end recording in integration tests. | 2026-12-21 |
| `test_sound` (`test_stream_is_paced_and_silent_without_tone`, `test_dead_player_logs_once_and_set_does_not_block`) | [adas/tests/test_sound.py](../../adas/tests/test_sound.py) | Real-time wall-clock pacing checks (`time.sleep(1.0)` asserting `0.8 * SAMPLE_RATE <= n <= 1.3 * SAMPLE_RATE`; `time.monotonic() - t < 0.2`) fail when OS thread scheduling or subprocess startup lags under parallel load. | `QA reviewer` | Run `pytest adas/tests/test_sound.py -v` isolated; inject a deterministic virtual clock into `sound.Player` pacing tests instead of wall-clock `time.sleep`. | 2026-12-21 |
| `test_mpc::test_solve_time_p99_under_5ms` | [adas/tests/test_mpc.py](../../adas/tests/test_mpc.py) | Wall-clock `p99 < 5e-3` s across 3 passes of 200 MPC steps (with `_model` and `_terminal_cost` caches cleared) is sensitive to parallel load and Intel hybrid P/E-core scheduling on PC A (i5-13500: P-core 1.0–3.5 ms vs E-core 3.7–9.6 ms; observed 8.7–10.4 ms under full-suite load). | `dev-control` | Run `pytest adas/tests/test_mpc.py -k test_solve_time_p99_under_5ms` isolated (or pinned to P-cores via `taskset`); move strict latency gating to `tools/profile_loop.py` / dedicated perf CI job. | 2026-12-28 |
