"""Statistics for a paired study: sample size from the smallest effect worth detecting, and paired intervals.

Unit: one pair = one panel case (task, layout, seed) run once under the reference arm and once under a treatment
arm. Success is the native judgment on the planned basis (an attempt that did not complete counts as no success).

- ``mcnemar_power``: exact power of the two-sided exact McNemar (sign) test, enumerating every outcome of n pairs
  when the treatment alone succeeds with probability p10 and the reference alone with p01.
- ``pairs_needed`` / ``detectable_effect``: the pairs a target power needs for an effect, and the effect n pairs
  detect; effect = p10 - p01 in absolute success-rate units (0.20 = 20 percentage points).
- ``equivalence_power``: normal-approximation power to show |p10 - p01| < margin (two one-sided tests).
- ``newcombe_paired``: Newcombe's (1998) method-10 interval for a paired difference of proportions (Wilson
  intervals of each arm combined with the phi correlation of the 2x2 table); stays informative when few pairs
  disagree, where the Wald interval collapses.
- ``mean_power`` / ``pairs_needed_mean`` / ``detectable_mean`` / ``equivalence_power_mean``: the same for a mean
  score difference (normal approximation with the SD of the per-case difference).

Bootstrap intervals and the sign-flip and Wilcoxon tests of the analysis are eval/stable's (``oeh_eval.paired``,
used by its tables and by the study report), so one definition gives one number.
"""

from __future__ import annotations

from functools import lru_cache
import math

Z95 = 1.959963984540054


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar (sign) test; the same rule as ``oeh_eval.tables.mcnemar_exact``."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


@lru_cache(maxsize=None)
def _rejects(m: int, alpha: float) -> tuple[bool, ...]:
    """For m discordant pairs: whether b = 0..m treatment-only successes reject at level alpha."""
    return tuple(mcnemar_exact(b, m - b) < alpha for b in range(m + 1))


def _log_trinomial(n: int, b: int, c: int, p10: float, p01: float) -> float:
    rest = n - b - c
    q = 1.0 - p10 - p01
    value = math.lgamma(n + 1) - math.lgamma(b + 1) - math.lgamma(c + 1) - math.lgamma(rest + 1)
    for count, p in ((b, p10), (c, p01), (rest, q)):
        if count:
            if p <= 0:
                return -math.inf
            value += count * math.log(p)
    return value


def _check_rates(p10: float, p01: float) -> None:
    if not (0 <= p10 <= 1 and 0 <= p01 <= 1 and p10 + p01 <= 1):
        raise ValueError(f"discordant rates must satisfy 0 <= p10, p01 and p10 + p01 <= 1, got {p10}, {p01}")


def mcnemar_power(n: int, p10: float, p01: float, alpha: float = 0.05) -> float:
    """P(exact two-sided McNemar rejects) for n pairs; direction-free (a loss is detected like a gain)."""
    _check_rates(p10, p01)
    if n <= 0:
        return 0.0
    total = 0.0
    for b in range(n + 1):
        for c in range(n - b + 1):
            if _rejects(b + c, alpha)[b]:
                log_p = _log_trinomial(n, b, c, p10, p01)
                if log_p > -math.inf:
                    total += math.exp(log_p)
    return min(1.0, total)


def pairs_needed(effect: float, loss: float, *, alpha: float = 0.05, power: float = 0.8,
                 limit: int = 2000) -> int | None:
    """Smallest n whose exact power reaches ``power`` for p10 = loss + effect, p01 = loss (None beyond ``limit``).

    Exact power is saw-toothed in n; the n returned also holds the target for the next four n, so adding a pair
    never drops below it in practice.
    """
    p10, p01 = loss + effect, loss
    _check_rates(p10, p01)
    # Normal approximation as a starting point, then walk up.
    psi = p10 + p01
    if effect <= 0 or psi <= 0:
        return None
    za, zb = _z(1 - alpha / 2), _z(power)
    start = max(1, int(((za * math.sqrt(psi) + zb * math.sqrt(max(psi - effect ** 2, 0.0))) / effect) ** 2 * 0.8))
    n = start
    while n <= limit:
        if all(mcnemar_power(n + k, p10, p01, alpha) >= power for k in range(5)):
            # step back while the target still holds (the start may overshoot)
            while n > 1 and all(mcnemar_power(n - 1 + k, p10, p01, alpha) >= power for k in range(5)):
                n -= 1
            return n
        n += 1
    return None


def detectable_effect(n: int, loss: float, *, alpha: float = 0.05, power: float = 0.8,
                      step: float = 0.005) -> float | None:
    """Smallest effect (p10 - p01, in steps of ``step``) that n pairs detect with the target power."""
    effect = step
    while loss + effect + loss <= 1:
        if mcnemar_power(n, loss + effect, loss, alpha) >= power:
            return round(effect, 6)
        effect += step
    return None


def equivalence_power(n: int, discordance: float, margin: float, *, alpha: float = 0.05) -> float:
    """Normal-approximation power of two one-sided tests to show |difference| < margin when the true difference
    is 0 and a fraction ``discordance`` of pairs disagree (SE = sqrt(discordance / n))."""
    if n <= 0 or discordance <= 0:
        return 1.0 if n > 0 else 0.0
    se = math.sqrt(discordance / n)
    z = margin / se - _z(1 - alpha)
    return max(0.0, 1 - 2 * _phi(-z)) if z > 0 else 0.0


def _phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def _z(p: float) -> float:
    """Standard normal quantile (Acklam's rational approximation, refined by one Newton step)."""
    if not 0 < p < 1:
        raise ValueError("quantile needs 0 < p < 1")
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    low = 0.02425
    if p < low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p > 1 - low:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    error = _phi(x) - p
    return x - error * math.sqrt(2 * math.pi) * math.exp(x * x / 2)


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (0.0 if successes == 0 else max(0.0, centre - half), 1.0 if successes == n else min(1.0, centre + half))


def newcombe_paired(both: int, treatment_only: int, reference_only: int, neither: int,
                    z: float = Z95) -> tuple[float, float] | None:
    """Newcombe (1998) method 10 for d = p(treatment) - p(reference) from a paired 2x2 table."""
    a, b, c, d = both, treatment_only, reference_only, neither
    n = a + b + c + d
    if n == 0:
        return None
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    denominator = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(denominator) if denominator > 0 else 0.0
    diff = p1 - p2
    lower = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    upper = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return max(-1.0, lower), min(1.0, upper)


def sign_test(positive: int, negative: int) -> float:
    """Two-sided exact sign test over tasks (ties dropped): the task-level consistency check."""
    return mcnemar_exact(positive, negative)


# ---------------------------------------------------------------- paired mean difference (native score)
#
# For a score metric (RoboDojo's native score, 1.0 for a success, else the partial credit) the pair's statistic is the
# per-case difference treatment - reference. Planning uses the normal approximation with the SD of that difference
# (``sd``); the analysis (``oeh_eval.paired``) uses a sign-flip permutation test and bootstrap intervals, which need
# no normality (scores pile up at 0 and 1).

def mean_power(n: int, delta: float, sd: float, *, alpha: float = 0.05) -> float:
    """Normal-approximation power of a two-sided paired test for a mean difference ``delta`` with difference SD."""
    if n <= 0 or sd <= 0:
        return 0.0
    shift = abs(delta) * math.sqrt(n) / sd
    z = _z(1 - alpha / 2)
    return min(1.0, _phi(shift - z) + _phi(-shift - z))


def pairs_needed_mean(delta: float, sd: float, *, alpha: float = 0.05, power: float = 0.8) -> int | None:
    if delta <= 0 or sd <= 0:
        return None
    return math.ceil(((_z(1 - alpha / 2) + _z(power)) * sd / delta) ** 2)


def detectable_mean(n: int, sd: float, *, alpha: float = 0.05, power: float = 0.8) -> float | None:
    if n <= 0 or sd <= 0:
        return None
    return (_z(1 - alpha / 2) + _z(power)) * sd / math.sqrt(n)


def equivalence_power_mean(n: int, sd: float, margin: float, *, alpha: float = 0.05) -> float:
    """Two one-sided tests: power to show |mean difference| < margin when the true difference is 0."""
    if n <= 0 or sd <= 0:
        return 1.0 if n > 0 else 0.0
    z = margin * math.sqrt(n) / sd - _z(1 - alpha)
    return max(0.0, 1 - 2 * _phi(-z)) if z > 0 else 0.0
