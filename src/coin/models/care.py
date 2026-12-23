"""CARE-EDA: context-adaptive mixture of complementary permutation EDAs."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .hbsa import EHBSA, NHBSA, HBSAConfig
from .rose import ROSE, TemplateROSE, RoseConfig
from .edge import EdgeConfig
from .edge_reference import ReferenceEdgeCoin
from .position import PositionCoin
from .template_coin import TemplateEdgeCoin, TemplatePositionCoin


@dataclass(frozen=True, slots=True)
class CareConfig:
    problem_size: int
    population_size: int = 100
    selection_ratio: int = 50
    rose_selection_ratio: int = 10
    bias_ratio: float = .005
    smoothing: float = 1.0
    minimum_share: float = .10
    allocation_mode: Literal["legacy_double_floor", "direct_floored_weights"] = "direct_floored_weights"
    credit_memory: float = .80
    temperature: float = .25
    template_enabled: bool = False
    template_sample_ratio: int = 50
    objective: Literal["min", "max"] = "min"

    def __post_init__(self):
        if self.problem_size < 2: raise ValueError("problem_size must be at least 2")
        if self.population_size < 3: raise ValueError("population_size must be at least 3")
        if not 1 <= self.selection_ratio <= 100: raise ValueError("invalid selection ratio")
        if not 1 <= self.rose_selection_ratio <= 100: raise ValueError("invalid ROSE selection ratio")
        if not 0 <= self.minimum_share < 1 / 3: raise ValueError("minimum_share must be in [0, 1/3)")
        if self.allocation_mode not in ("legacy_double_floor", "direct_floored_weights"):
            raise ValueError("invalid allocation_mode")
        if not 0 <= self.credit_memory < 1: raise ValueError("credit_memory must be in [0, 1)")
        if self.temperature <= 0: raise ValueError("temperature must be positive")
        if not 1 <= self.template_sample_ratio <= 100: raise ValueError("invalid template sample ratio")


@dataclass(slots=True)
class CareStatistics:
    expert_statistics: list[tuple[object, object]]
    utilities: np.ndarray
    counts: np.ndarray


class CAREEDA:
    """Adaptive offspring allocation across edge, position, and relative-order experts.

    Credit is based on each expert's mean within-generation rank.  Exponential
    smoothing stabilizes the allocation, while ``minimum_share`` preserves
    exploration and makes representation collapse impossible.
    """
    names = ("EHBSA", "NHBSA", "ROSE")

    def __init__(self, config: CareConfig, *, seed: int = 0):
        self.config = config
        hbsa = dict(problem_size=config.problem_size, population_size=config.population_size,
                    selection_ratio=config.selection_ratio, bias_ratio=config.bias_ratio,
                    sampling_mode="wt" if config.template_enabled else "wo",
                    template_sample_ratio=config.template_sample_ratio,
                    objective=config.objective)
        rose_factory = TemplateROSE if config.template_enabled else ROSE
        self.experts = (
            EHBSA(HBSAConfig(**hbsa), seed=seed + 0x101),
            NHBSA(HBSAConfig(**hbsa), seed=seed + 0x202),
            rose_factory(RoseConfig(problem_size=config.problem_size,
                            population_size=config.population_size,
                            selection_ratio=config.rose_selection_ratio,
                            smoothing=config.smoothing, reference_selection="mean",
                            template_enabled=config.template_enabled,
                            template_sample_ratio=config.template_sample_ratio,
                            objective=config.objective), seed=seed + 0x303),
        )
        self.weights = np.full(3, 1 / 3, dtype=float)
        self.credits = np.zeros(3, dtype=float)
        self._labels = np.empty(0, dtype=np.int8)
        self._counts = np.zeros(3, dtype=int)
        self.allocation_history = []
        self.weight_history: list[list[float]] = []
        self.utility_history: list[list[float]] = []
        self.effective_population: np.ndarray | None = None
        self.effective_fitness: np.ndarray | None = None

    def _allocate(self) -> np.ndarray:
        n = self.config.population_size
        if self.config.allocation_mode == "direct_floored_weights":
            # CARE v2: self.weights already contains the minimum-share floor.
            # Convert it directly to integer quotas instead of applying the
            # configured floor a second time (the legacy v1 behavior).
            raw = self.weights * n
            counts = np.floor(raw).astype(int)
            for index in np.argsort(-(raw - np.floor(raw)))[:n - int(counts.sum())]:
                counts[index] += 1
            for index in np.flatnonzero(counts == 0):
                counts[np.argmax(counts)] -= 1
                counts[index] = 1
            return counts
        floor = int(np.floor(n * self.config.minimum_share))
        remaining = n - 3 * floor
        raw = self.weights * remaining
        counts = np.floor(raw).astype(int) + floor
        for index in np.argsort(-(raw - np.floor(raw)))[:n - int(counts.sum())]:
            counts[index] += 1
        return counts

    def generate_population(self) -> np.ndarray:
        self._counts = self._allocate()
        self.allocation_history.append(self._counts.tolist())
        blocks = []
        labels = []
        for index, (expert, count) in enumerate(zip(self.experts, self._counts)):
            # Generate exactly the assigned quota. This matters for WT because
            # every offspring has a paired parent used by replacement.
            expert.config = replace(expert.config, population_size=int(count))
            generated = expert.generate_population()
            blocks.append(generated)
            labels.extend([index] * int(count))
        self._labels = np.asarray(labels, dtype=np.int8)
        return np.vstack(blocks).astype(np.int16, copy=False)

    def statistics(self, population: np.ndarray, fitness: np.ndarray) -> tuple[CareStatistics, None]:
        population = np.asarray(population, dtype=np.int16)
        fitness = np.asarray(fitness, dtype=float)
        order = np.argsort(fitness)
        if self.config.objective == "max": order = order[::-1]
        ranks = np.empty(len(fitness), dtype=float)
        ranks[order] = np.arange(len(fitness), dtype=float)
        normalized = ranks / max(1, len(fitness) - 1)
        utilities = np.zeros(3, dtype=float)
        expert_statistics = []
        effective_population = population.copy()
        effective_fitness = fitness.copy()
        for index, expert in enumerate(self.experts):
            mask = self._labels == index
            utilities[index] = 1.0 - float(normalized[mask].mean())
            statistics, punishments = expert.statistics(population[mask], fitness[mask])
            expert_statistics.append((statistics, punishments))
            ep = getattr(expert, "effective_population", None)
            ef = getattr(expert, "effective_fitness", None)
            if ep is not None and ef is not None:
                effective_population[mask] = ep
                effective_fitness[mask] = ef
        self.effective_population = effective_population
        self.effective_fitness = effective_fitness
        return CareStatistics(expert_statistics, utilities, self._counts.copy()), None

    def update(self, statistics: CareStatistics, _unused: None) -> None:
        for expert, values in zip(self.experts, statistics.expert_statistics):
            expert.update(*values)
        memory = self.config.credit_memory
        self.credits = memory * self.credits + (1 - memory) * statistics.utilities
        logits = (self.credits - self.credits.max()) / self.config.temperature
        adaptive = np.exp(logits); adaptive /= adaptive.sum()
        floor_mass = 3 * self.config.minimum_share
        self.weights = self.config.minimum_share + (1 - floor_mass) * adaptive
        self.weight_history.append(self.weights.tolist())
        self.utility_history.append(statistics.utilities.tolist())

    def diagnostics(self) -> dict[str, object]:
        return {
            "experts": list(self.names),
            "final_weights": dict(zip(self.names, self.weights.tolist())),
            "final_credits": dict(zip(self.names, self.credits.tolist())),
            "last_allocation": dict(zip(self.names, self._counts.astype(int).tolist())),
            "allocation_history": self.allocation_history,
            "weight_history": self.weight_history,
            "utility_history": self.utility_history,
        }


class CARECoinEDA(CAREEDA):
    """CARE controller using COIN, NB-COIN, and ROSE experts."""

    names = ("COIN", "NB-COIN", "ROSE")

    def __init__(self, config: CareConfig, *, seed: int = 0):
        self.config = config
        edge = EdgeConfig(problem_size=config.problem_size,
                          population_size=config.population_size,
                          reward_ratio=5, punishment_ratio=5, training_rate=5,
                          objective=config.objective, learning_mode="conservative")
        edge_factory = TemplateEdgeCoin if config.template_enabled else ReferenceEdgeCoin
        node_factory = TemplatePositionCoin if config.template_enabled else PositionCoin
        rose_factory = TemplateROSE if config.template_enabled else ROSE
        self.experts = (
            edge_factory(edge, seed=seed + 0x101),
            node_factory(edge, seed=seed + 0x202),
            rose_factory(RoseConfig(problem_size=config.problem_size,
                            population_size=config.population_size,
                            selection_ratio=config.rose_selection_ratio,
                            smoothing=config.smoothing, reference_selection="mean",
                            template_enabled=config.template_enabled,
                            template_sample_ratio=config.template_sample_ratio,
                            objective=config.objective), seed=seed + 0x303),
        )
        self.weights = np.full(3, 1 / 3, dtype=float)
        self.credits = np.zeros(3, dtype=float)
        self._labels = np.empty(0, dtype=np.int8)
        self._counts = np.zeros(3, dtype=int)
        self.allocation_history = []
        self.weight_history = []
        self.utility_history = []
        self.effective_population = None
        self.effective_fitness = None

    def resolve_replacement(self, population: np.ndarray, values: np.ndarray,
                            fitness: np.ndarray):
        """Apply paired replacement inside each expert quota before CARE credit."""
        if not self.config.template_enabled:
            return population, values, fitness
        population = np.asarray(population).copy()
        values = np.asarray(values).copy()
        fitness = np.asarray(fitness, dtype=float).copy()
        for index, expert in enumerate(self.experts):
            replacement = getattr(expert, "resolve_replacement", None)
            if replacement is None:
                continue
            mask = self._labels == index
            p, v, f = replacement(population[mask], values[mask], fitness[mask])
            population[mask], values[mask], fitness[mask] = p, v, f
        return population, values, fitness
