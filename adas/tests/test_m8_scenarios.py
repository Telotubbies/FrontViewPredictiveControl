"""M8 scenario campaign: every catalogue scenario x seed must satisfy the property oracle.

Runs the closed-loop surrogate over the whole scenario catalogue (adas/sim/scenario.py) and
checks the safety/liveness properties plus the scenario's pass criteria via
metrics.evaluate_run. `inconclusive` and `not_applicable` checks pass: a bounded-eventually
deadline after the end of the log is not evidence of failure, and an untriggered antecedent is
not evidence of success. [SIM-SURROGATE] - this is an oracle over surrogate runs, not a proof.
"""
from __future__ import annotations

import pytest

from adas.sim.metrics import evaluate_run
from adas.sim.runner import RunConfig, run_scenario
from adas.sim.scenario import Scenario, catalogue

SEEDS = (0, 1, 2)
CASES = [(sc, seed) for sc in catalogue() for seed in SEEDS]


@pytest.mark.parametrize(("sc", "seed"), CASES, ids=[f"{sc.name}-s{seed}" for sc, seed in CASES])
def test_scenario_satisfies_the_oracle(sc: Scenario, seed: int) -> None:
    log = run_scenario(sc, seed)
    bad = [c for c in evaluate_run(log, sc, RunConfig()) if not c.ok]
    assert not bad, f"{sc.name} seed {seed}:\n" + "\n".join(
        f"  {c.name}: {c.detail}" for c in bad)
