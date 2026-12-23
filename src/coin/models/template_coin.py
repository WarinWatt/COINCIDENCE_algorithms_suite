"""Punched-template variants of the original Edge and Node COIN models."""
from __future__ import annotations

import numpy as np

from coin.core.random_state import SplitMix64
from .edge import EdgeConfig
from .edge_reference import ReferenceEdgeCoin
from .hbsa import sample_template_positions
from .position import PositionCoin


class _TemplateReplacement:
    """Shared 50%-punch sampling and one-to-one parent/child replacement state."""

    variant_name = "template_coin"
    template_sample_ratio = 50

    def _init_template_state(self, seed: int) -> None:
        self._template_rng = SplitMix64(seed ^ 0xA0761D6478BD642F)
        self._templates: np.ndarray | None = None
        self._template_values: np.ndarray | None = None
        self._template_fitness: np.ndarray | None = None
        self._pending_indices: np.ndarray | None = None

    def _parent_order(self) -> np.ndarray | None:
        if self._templates is None:
            return None
        parent_count = len(self._templates)
        target_count = int(self.config.population_size)
        chunks = []
        remaining = target_count
        while remaining:
            chunk = np.arange(parent_count, dtype=np.int16)
            for index in range(len(chunk) - 1, 0, -1):
                other = self._template_rng.randbelow(index + 1)
                chunk[index], chunk[other] = chunk[other], chunk[index]
            chunks.append(chunk[:remaining])
            remaining -= len(chunks[-1])
        order = np.concatenate(chunks)
        self._pending_indices = order
        return order

    def resolve_replacement(self, population: np.ndarray, values: np.ndarray,
                            fitness: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        population = np.asarray(population).copy()
        values = np.asarray(values).copy()
        fitness = np.asarray(fitness, dtype=float).copy()
        if self._pending_indices is not None and self._template_fitness is not None:
            indices = self._pending_indices
            parent_fitness = self._template_fitness[indices]
            take_parent = parent_fitness <= fitness
            population[take_parent] = self._templates[indices][take_parent]
            values[take_parent] = self._template_values[indices][take_parent]
            fitness[take_parent] = parent_fitness[take_parent]
        self._templates = population.copy()
        self._template_values = values.copy()
        self._template_fitness = fitness.copy()
        return population, values, fitness

    def _punched_positions(self) -> np.ndarray:
        return sample_template_positions(
            self._template_rng, self.config.problem_size, self.template_sample_ratio
        )


class TemplateEdgeCoin(_TemplateReplacement, ReferenceEdgeCoin):
    """Edge COIN/WT: preserve half a parent and resample punched positions by edges."""

    variant_name = "edge_coin_wt"

    def __init__(self, config: EdgeConfig, *, seed: int = 0):
        super().__init__(config, seed=seed)
        self._init_template_state(seed)

    def generate_population(self) -> np.ndarray:
        order = self._parent_order()
        if order is None:
            return super().generate_population()
        result = np.empty((len(order), self.config.problem_size), dtype=self._templates.dtype)
        for row, parent_index in enumerate(order):
            template = self._templates[int(parent_index)]
            punched = self._punched_positions()
            child = template.copy()
            available = np.asarray(sorted(int(template[p]) for p in punched), dtype=np.int16)
            for position in punched:
                if position == 0:
                    weights = self.weights[:, available].sum(axis=0)
                else:
                    weights = self.weights[int(child[position - 1]), available]
                total = int(weights.sum())
                threshold = self._template_rng.randbelow(total)
                chosen = int(available[np.searchsorted(np.cumsum(weights), threshold, side="right")])
                child[position] = chosen
                available = available[available != chosen]
            result[row] = child
        return result


class TemplatePositionCoin(_TemplateReplacement, PositionCoin):
    """NB-COIN/WT: preserve half a parent and resample punched positions by nodes."""

    variant_name = "position_coin_wt"

    def __init__(self, config: EdgeConfig, *, seed: int = 0):
        super().__init__(config, seed=seed)
        self._init_template_state(seed)

    def generate_population(self) -> np.ndarray:
        order = self._parent_order()
        if order is None:
            return super().generate_population()
        result = np.empty((len(order), self.config.problem_size), dtype=self._templates.dtype)
        for row, parent_index in enumerate(order):
            template = self._templates[int(parent_index)]
            punched = self._punched_positions()
            child = template.copy()
            available = np.asarray(sorted(int(template[p]) for p in punched), dtype=np.int16)
            for position in punched:
                weights = self.weights[int(position), available]
                total = int(weights.sum())
                threshold = self._template_rng.randbelow(total)
                chosen = int(available[np.searchsorted(np.cumsum(weights), threshold, side="right")])
                child[position] = chosen
                available = available[available != chosen]
            result[row] = child
        return result
