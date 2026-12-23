"""Flow-shop POLE with independent preference-conditioned edge models."""
from itertools import product

import numpy as np
from numba import njit

from .edge_optimized import _randbelow


@njit(cache=True)
def _draw(weights, size, state):
    n = len(weights)
    population = np.empty((size, n), dtype=np.int16)
    for order in population:
        state, first = _randbelow(state, n)
        order[0] = first
        used = np.zeros(n, dtype=np.bool_)
        used[first] = True
        for position in range(1, n):
            row = weights[order[position - 1]]
            total = 0.0
            for job in range(n):
                if not used[job]:
                    total += row[job]
            state, draw = _randbelow(state, 2**53)
            threshold = draw / 2**53 * total
            selected = -1
            for job in range(n):
                if not used[job]:
                    selected = job
                    threshold -= row[job]
                    if threshold < 0:
                        break
            order[position] = selected
            used[selected] = True
    return population, state



@njit(cache=True)
def project(weights, signed):
    m = len(weights)
    floor = 1e-6 / m
    values = weights + (0.1 / m) * (signed - signed.mean())
    if values.min() >= floor:
        return values
    shifted = values - floor
    ranked = np.sort(shifted)[::-1]
    thresholds = (np.cumsum(ranked) - (1 - floor * m)) / np.arange(1, m + 1)
    offset = thresholds[np.flatnonzero(ranked > thresholds)[-1]]
    return np.maximum(shifted - offset, 0) + floor


@njit(cache=True)
def _refill(weights, start, parents, offsets, lengths, draws):
    children = parents.copy()
    n = len(start)
    for i, child in enumerate(children):
        indices = (offsets[i] + np.arange(lengths[i])) % n
        left = child[indices].copy()
        for j, k in enumerate(indices):
            row = start if k == 0 else weights[child[k - 1]]
            size = len(left) - j
            threshold = draws[i, j] * row[left[:size]].sum()
            for h in range(size):
                threshold -= row[left[h]]
                if threshold < 0 or h == size - 1:
                    child[k] = left[h]
                    left[h] = left[size - 1]
                    break
    return children


class Pole:
    """One preference per batch, including the initial random batch."""
    delta = False

    def __init__(self, config, objectives, *, seed=0):
        if objectives not in (2, 3) or config.objective != "min":
            raise ValueError("POLE requires two or three minimized objectives")
        n = config.problem_size
        if self.delta and n < 3:
            raise ValueError("template POLE needs at least three items")
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.state = np.uint64(seed)
        divisions = 4 if objectives == 2 else 3
        self.grid = np.asarray([p for p in product(range(divisions + 1), repeat=objectives)
                                if sum(p) == divisions]) / divisions
        weights = np.full((n, n), 1 / (n - 1))
        np.fill_diagonal(weights, 0)
        self.weights = np.repeat(weights[None], len(self.grid), axis=0)
        self.starts = np.full((len(self.grid), n), 1 / n)
        self.scale = None
        self.pending = []

    def generate_population(self):
        if not self.pending:
            self.pending = self.rng.permutation(len(self.grid)).tolist()
        self.active = w = self.pending.pop()
        n, size = self.config.problem_size, self.config.population_size
        if self.scale is None:
            return np.asarray([self.rng.permutation(n) for _ in range(size)], dtype=np.int16)
        if self.delta:
            a = self.rng.integers(1, n, size)
            b = self.rng.integers(1, n - 1, size)
            b += b >= a
            return _refill(self.weights[w], self.starts[w], self.bank[w],
                           self.rng.integers(n, size=size), np.minimum(a, b),
                           self.rng.random((size, n)))
        population, state = _draw(self.weights[w], size, self.state)
        self.state = np.uint64(state)
        return population

    def observe(self, population, values):
        w = self.active
        first = self.scale is None
        if first:
            self.scale = values.mean(axis=0)
            self.scale[self.scale <= 0] = 1.0
            if self.delta:
                self.bank = np.repeat(population[None], len(self.grid), axis=0)
                self.quality = self.grid @ (values / self.scale).T
        scores = (values / self.scale) @ self.grid[w]
        if self.delta and not first:
            improved = scores < self.quality[w]
            good, bad = population[improved], self.bank[w, improved]
            self.bank[w, improved] = good
            self.quality[w, improved] = scores[improved]
        else:
            order = self.rng.permutation(len(scores))
            ranked = population[order[np.argsort(scores[order], kind="stable")]]
            k = max(1, round(.05 * len(scores)))
            good, bad = ranked[:k], ranked[-k:]
        counts = np.zeros_like(self.weights[w])
        start = np.zeros(self.config.problem_size)
        for group, sign in ((good, 1), (bad, -1)):
            np.add.at(counts, (group.ravel(), np.roll(group, -1, axis=1).ravel()), sign)
            np.add.at(start, group[:, 0], sign)
        for row in np.flatnonzero(counts.any(axis=1)):
            valid = self.weights[w, row] > 0
            self.weights[w, row, valid] = project(self.weights[w, row, valid], counts[row, valid])
        if self.delta:
            self.starts[w] = project(self.starts[w], start)


class PoleStartDelta(Pole):
    """POLE-SNE/Wt-Delta with cyclic refill and strict paired replacement."""
    delta = True
