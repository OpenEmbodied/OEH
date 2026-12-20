"""Paired statistics on per-case native scores: exact sign-flip test, exact Wilcoxon signed-rank test, bootstrap CI.

Pure Python (oeh-eval has no numeric dependency) and deterministic: the bootstrap and the Monte Carlo fallback draw
from a fixed seed, so the same sealed records always give the same tables.

- sign_flip: the permutation test for the mean paired difference. Under H0 each nonzero difference is as likely to
  have either sign; the p value is the share of the 2^m sign assignments whose |sum| reaches the observed one. It is
  enumerated exactly: directly, or through an integer DP when the differences lie on a 10^-k grid (RoboDojo's partial
  scores do); only otherwise a seeded Monte Carlo, and the method says so.
- wilcoxon_signed_rank: zero differences dropped, tied |differences| share their average rank, the null distribution
  of W+ enumerated exactly (twice an average rank is an integer).
- bootstrap_mean_ci: the percentile 95% interval of the mean difference over resampled pairs;
  task_bootstrap_mean_ci the same with whole tasks resampled (between-task spread included).
"""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Sequence

SEED = 20260928
BOOTSTRAP_DRAWS = 10_000
MONTE_CARLO_DRAWS = 50_000
MAX_DP_TOTAL = 20_000  # largest sum of grid weights the exact DP takes (keeps a 50-pair table under a second)
_EPS = 1e-9


def _grid(values: Sequence[float]) -> tuple[int, list[int]] | None:
    """The smallest 10^k (k <= 4) that makes every value an integer, with those integers; None if none does."""
    for scale in (1, 10, 100, 1000, 10000):
        ints = [round(value * scale) for value in values]
        if all(abs(i - value * scale) < 1e-6 for i, value in zip(ints, values)):
            return scale, ints
    return None


def sign_flip(differences: Sequence[float]) -> tuple[float, str]:
    """Two-sided permutation p of the mean paired difference, and how it was computed."""
    nonzero = [d for d in differences if abs(d) > _EPS]
    m = len(nonzero)
    if m == 0:
        return 1.0, "exact"
    observed = abs(sum(nonzero))
    grid = _grid([abs(d) for d in nonzero])
    if grid and sum(grid[1]) <= MAX_DP_TOTAL:
        scale, weights = grid
        counts: dict[int, int] = {0: 1}
        for weight in weights:
            following: dict[int, int] = defaultdict(int)
            for total, count in counts.items():
                following[total + weight] += count
                following[total - weight] += count
            counts = following
        target = round(observed * scale)
        return sum(count for total, count in counts.items() if abs(total) >= target) / 2 ** m, "exact"
    rng = random.Random(SEED)
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in nonzero)) >= observed - _EPS
               for _ in range(MONTE_CARLO_DRAWS))
    return (hits + 1) / (MONTE_CARLO_DRAWS + 1), f"Monte Carlo, {MONTE_CARLO_DRAWS} sign flips"


def wilcoxon_signed_rank(differences: Sequence[float]) -> float:
    """Two-sided exact p of the Wilcoxon signed-rank test."""
    nonzero = [d for d in differences if abs(d) > _EPS]
    n = len(nonzero)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(nonzero[i]))
    doubled = [0] * n  # twice each average rank: an integer
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(nonzero[order[j + 1]]) - abs(nonzero[order[i]])) <= _EPS:
            j += 1
        for k in range(i, j + 1):
            doubled[order[k]] = i + j + 2  # 2 x the mean of ranks i+1 .. j+1
        i = j + 1
    total = sum(doubled)
    w_plus = sum(rank for rank, d in zip(doubled, nonzero) if d > 0)
    counts: dict[int, int] = {0: 1}
    for rank in doubled:
        following: dict[int, int] = defaultdict(int)
        for value, count in counts.items():
            following[value] += count
            following[value + rank] += count
        counts = following
    deviation = abs(2 * w_plus - total)
    return sum(count for value, count in counts.items() if abs(2 * value - total) >= deviation) / 2 ** n


def task_bootstrap_mean_ci(groups: Sequence[Sequence[float]], *, draws: int = BOOTSTRAP_DRAWS,
                           seed: int = SEED) -> tuple[float, float] | None:
    """Percentile 95% interval of the mean difference when whole tasks are resampled with replacement (a cluster
    bootstrap: cases of one task share its difficulty, so this interval also carries the between-task spread). None
    below two tasks: one task has no spread to resample, and a zero-width interval would read as certainty."""
    groups = [list(group) for group in groups if group]
    if len(groups) < 2:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        drawn = [groups[rng.randrange(len(groups))] for _ in groups]
        pooled = [value for group in drawn for value in group]
        means.append(sum(pooled) / len(pooled))
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def bootstrap_mean_ci(differences: Sequence[float], *, draws: int = BOOTSTRAP_DRAWS,
                      seed: int = SEED) -> tuple[float, float] | None:
    """Percentile 95% interval of the mean difference over pairs resampled with replacement. None below two pairs:
    a single pair resamples to itself, and a zero-width interval would read as certainty."""
    n = len(differences)
    if n < 2:
        return None
    rng = random.Random(seed)
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]
