import numpy as np
import pytest
from coin.experiments import ExperimentConfiguration, ExperimentRunner
from coin.models import EdgeConfig, PoleStartDelta, ProjectedEcho4
from coin.problems.flowshop.taillard import taillard_instance


@pytest.mark.parametrize("dimensions", [1, 2, 3])
def test_suite_dispatch(dimensions):
    keys = ("care_eda", "care_eda_wt", "care_coin_eda", "care_coin_eda_wt",
            "echo_3", "echo_4", "echo_3_projected", "echo_4_projected")
    if dimensions > 1:
        keys = tuple("mo_" + k for k in keys) + ("mo_pole", "mo_pole_start_delta")
    config = ExperimentConfiguration(
        algorithms=keys, population_size=30, evaluation_budget=360, maximum_generations=12,
        objectives=("makespan", "total_flow_time", "total_machine_idle_time")[:dimensions],
    )
    runs = ExperimentRunner().run(taillard_instance("ta001"), config).runs
    assert len(runs) == len(keys)
    for key, run in zip(keys, runs):
        assert run.evaluations == 360
        assert all(sorted(p) == list(range(20)) for p in run.permutations)
        if "care" in key:
            counts = run.metadata["care_diagnostics"]["allocation_history"]
            assert len(counts) == 12 and all(sum(c) == 30 for c in counts)


def test_pole_replay_and_parent_bank():
    config = EdgeConfig(problem_size=7, population_size=20, objective="min")
    a, b = [PoleStartDelta(config, 3, seed=42) for _ in range(2)]
    for g in range(24):
        x = a.generate_population()
        np.testing.assert_array_equal(x, b.generate_population())
        for model in (a, b):
            model.observe(x, x[:, :3].astype(float) + 1)
        if g:
            assert np.all(a.quality <= previous)
        previous = a.quality.copy()
        np.testing.assert_allclose(a.weights.sum(axis=2), 1)
        np.testing.assert_allclose(a.starts.sum(axis=1), 1)
        assert np.all(a.weights >= 0)


def test_echo_projection_preserves_support():
    model = ProjectedEcho4(EdgeConfig(problem_size=6, population_size=20))
    support = model.weights > 0
    pop = model.generate_population()
    good, bad = model.statistics(pop, np.arange(20))
    model.update(100 * good, 100 * bad)
    np.testing.assert_array_equal(support, model.weights > 0)
    np.testing.assert_allclose(model.weights.sum(axis=1), support.any(axis=1))
