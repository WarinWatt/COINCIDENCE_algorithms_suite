import numpy as np

from coin.core import PermutationCoinAlgorithm
from coin.models import CAREEDA, CareConfig
from coin.problems.flowshop import SMALL_3X2, FlowShopProblem


def test_care_generates_valid_population_and_preserves_exploration():
    model = CAREEDA(CareConfig(3, population_size=20), seed=42)
    problem = FlowShopProblem(SMALL_3X2.processing_times, ("makespan",))
    algorithm = PermutationCoinAlgorithm(model, problem)
    for _ in range(5):
        population, _ = algorithm.step()
        assert population.shape == (20, 3)
        assert all(sorted(row.tolist()) == [0, 1, 2] for row in population)
        assert np.all(model.weights >= .10)
        assert np.isclose(model.weights.sum(), 1.0)


def test_care_is_reproducible_and_records_credit_history():
    left = CAREEDA(CareConfig(3, population_size=21), seed=7)
    right = CAREEDA(CareConfig(3, population_size=21), seed=7)
    problem = FlowShopProblem(SMALL_3X2.processing_times, ("makespan",))
    a, b = PermutationCoinAlgorithm(left, problem), PermutationCoinAlgorithm(right, problem)
    for _ in range(4):
        pa, va = a.step(); pb, vb = b.step()
        np.testing.assert_array_equal(pa, pb); np.testing.assert_array_equal(va, vb)
    assert len(left.diagnostics()["weight_history"]) == 4


def test_care_wt_pairs_each_quota_with_a_parent():
    model = CAREEDA(CareConfig(3, population_size=20, template_enabled=True), seed=9)
    algorithm = PermutationCoinAlgorithm(
        model, FlowShopProblem(SMALL_3X2.processing_times, ("makespan",)))
    for _ in range(4):
        population, _ = algorithm.step()
        assert population.shape == (20, 3)
        assert sum(model._counts) == 20


def test_care_v2_converts_floored_weights_directly_to_quotas():
    model = CAREEDA(CareConfig(
        3, population_size=100, minimum_share=.10,
        allocation_mode="direct_floored_weights"), seed=42)
    model.weights = np.asarray([.10, .10, .80])
    np.testing.assert_array_equal(model._allocate(), [10, 10, 80])


def test_care_v1_keeps_legacy_double_floor_for_reproducibility():
    model = CAREEDA(CareConfig(
        3, population_size=100, minimum_share=.10,
        allocation_mode="legacy_double_floor"), seed=42)
    model.weights = np.asarray([.10, .10, .80])
    np.testing.assert_array_equal(model._allocate(), [17, 17, 66])


def test_care_default_is_corrected_direct_allocation():
    model = CAREEDA(CareConfig(3, population_size=100, minimum_share=.10), seed=42)
    model.weights = np.asarray([.10, .10, .80])
    np.testing.assert_array_equal(model._allocate(), [10, 10, 80])
