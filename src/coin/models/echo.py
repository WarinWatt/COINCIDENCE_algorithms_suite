"""Conservative cyclic k-mer learning with a matched two-job start."""
import numpy as np
from numba import njit

from .edge_optimized import _randbelow, _selection_bounds


@njit(cache=True)
def _sample(weights, size, state, context_length, uniform_start):
    n = weights.shape[1]
    population = np.empty((size, n), dtype=np.int16)
    for order in population:
        used = np.zeros(n, dtype=np.bool_)
        for position in range(n):
            row = -1
            if position >= uniform_start:
                row = 0
                for prior in range(position - context_length, position):
                    row = row * n + order[prior]
            total = 0
            for job in range(n):
                if not used[job]:
                    total += 1 if row == -1 else weights[row, job]
            state, threshold = _randbelow(state, total)
            for job in range(n):
                if not used[job]:
                    threshold -= 1 if row == -1 else weights[row, job]
                    if threshold < 0:
                        order[position] = job
                        used[job] = True
                        break
    return population, state


@njit(cache=True)
def _count(population, context_length):
    n = population.shape[1]
    counts = np.zeros((n ** context_length, n), dtype=np.int64)
    for order in population:
        for position in range(n):
            row = 0
            for prior in range(position - context_length, position):
                row = row * n + order[prior % n]
            counts[row, order[position]] += 1
    return counts


@njit(cache=True)
def _learn(weights, rewards, punishments, context_length):
    n = weights.shape[1]
    for row in range(weights.shape[0]):
        for target in range(n):
            for _ in range(punishments[row, target]):
                if weights[row, target] > n:
                    for job in range(n):
                        if weights[row, job] > 0:
                            weights[row, job] += 1
                    weights[row, target] -= n - context_length
    for row in range(weights.shape[0]):
        for target in range(n):
            for _ in range(rewards[row, target]):
                for job in range(n):
                    if weights[row, job] > n:
                        weights[row, job] -= 1
                        weights[row, target] += 1


class UniformStartCoin:
    """Edge COIN control with the first two jobs sampled uniformly."""
    context_length = 1
    uniform_start = 2

    def __init__(self, config, *, seed=0):
        n = config.problem_size
        if n <= self.context_length or n < self.uniform_start:
            raise ValueError("job count must exceed context length")
        if n ** (self.context_length + 1) > 16_000_000:
            raise ValueError("dense ECHO context exceeds 16 million entries")
        initial = round(n * 100 / config.training_rate)
        if initial < 1 or config.learning_mode != "conservative":
            raise ValueError("matched ECHO models require positive conservative weights")
        self.config = config
        self.state = np.uint64(seed)
        contexts = np.arange(n ** self.context_length)
        self.weights = np.full((len(contexts), n), initial, dtype=np.int64)
        digits = [(contexts // n ** i) % n for i in range(self.context_length)]
        for i, digit in enumerate(digits):
            self.weights[contexts, digit] = 0
            for previous in digits[:i]:
                self.weights[digit == previous] = 0

    def generate_population(self):
        population, state = _sample(
            self.weights, self.config.population_size, self.state,
            self.context_length, self.uniform_start
        )
        self.state = np.uint64(state)
        return population

    def statistics(self, population, fitness):
        ranked = population[np.argsort(fitness, kind="stable")]
        counts = []
        for reward, enabled, ratio in (
            (True, self.config.rewards_enabled, self.config.reward_ratio),
            (False, self.config.punishments_enabled, self.config.punishment_ratio),
        ):
            low, high = _selection_bounds(len(ranked), ratio, self.config.objective, reward)
            selected = ranked[low:high] if enabled else ranked[:0]
            counts.append(_count(selected, self.context_length))
        return tuple(counts)

    def update(self, rewards, punishments):
        _learn(self.weights, rewards, punishments, self.context_length)


class Echo3(UniformStartCoin):
    """Learn the next job conditioned on the previous two ordered jobs."""
    context_length = 2


class ThreeStartCoin(UniformStartCoin):
    uniform_start = 3


class ThreeStartEcho3(Echo3):
    uniform_start = 3


class Echo4(ThreeStartEcho3):
    """Learn the next job conditioned on the previous three ordered jobs."""
    context_length = 3


@njit(cache=True)
def _draw_probability(weights, size, state, context_length, uniform_start):
    n = weights.shape[1]
    population = np.empty((size, n), dtype=np.int16)
    for order in population:
        used = np.zeros(n, dtype=np.bool_)
        for position in range(n):
            row = -1
            if position >= uniform_start:
                row = 0
                for prior in range(position - context_length, position):
                    row = row * n + order[prior]
            total = 0
            for job in range(n):
                if not used[job]:
                    total += 1 if row == -1 else weights[row, job]
            state, draw = _randbelow(state, 2**53)
            threshold = draw / 2**53 * total
            for job in range(n):
                if not used[job]:
                    order[position] = job
                    threshold -= 1 if row == -1 else weights[row, job]
                    if threshold < 0:
                        break
            used[order[position]] = True
    return population, state



class ProjectedEcho3(Echo3):
    """Fixed context with centered signed counts and a floored simplex update."""

    def __init__(self, config, *, seed=0):
        super().__init__(config, seed=seed)
        self.weights = (self.weights > 0).astype(float) / (config.problem_size - self.context_length)

    def generate_population(self):
        population, state = _draw_probability(
            self.weights, self.config.population_size, self.state,
            self.context_length, self.uniform_start
        )
        self.state = np.uint64(state)
        return population

    def update(self, rewards, punishments):
        from .pole import project
        counts = rewards - punishments
        for row in np.flatnonzero(counts.any(axis=1)):
            valid = self.weights[row] > 0
            self.weights[row, valid] = project(self.weights[row, valid], counts[row, valid])


class ProjectedEcho4(ProjectedEcho3):
    context_length = 3
    uniform_start = 3
