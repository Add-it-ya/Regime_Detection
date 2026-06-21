"""Pure VaR coverage-test functions. No I/O, no plotting.

Implements Kupiec's proportion-of-failures (POF) test, Christoffersen's
independence test, their combination (conditional coverage), and the Basel
traffic-light rule. All functions take arrays/sequences in and return
dataclasses out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

_CRIT_1DF = float(chi2.ppf(0.95, 1))
_CRIT_2DF = float(chi2.ppf(0.95, 2))


@dataclass
class KupiecResult:
    n: int
    x: int
    expected: float
    breach_rate: float
    lr_stat: float
    p_value: float
    reject: bool


@dataclass
class ChristoffersenResult:
    lr_stat: float
    p_value: float
    reject: bool


@dataclass
class ConditionalCoverageResult:
    lr_stat: float
    p_value: float
    reject: bool


def _safe_log_term(count: float, prob: float) -> float:
    """Return count * ln(prob), with the limiting value 0 when count == 0."""
    if count == 0:
        return 0.0
    return count * math.log(prob)


def kupiec_pof(n: int, x: int, p: float) -> KupiecResult:
    """Kupiec (1995) unconditional-coverage (proportion-of-failures) test.

    n: number of observations, x: number of breaches, p: expected breach rate.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if x < 0 or x > n:
        raise ValueError(f"x must be in [0, n], got x={x}, n={n}")

    pi_hat = x / n
    ln_term = (
        _safe_log_term(n - x, 1 - p)
        + _safe_log_term(x, p)
        - _safe_log_term(n - x, 1 - pi_hat)
        - _safe_log_term(x, pi_hat)
    )
    lr_stat = -2.0 * ln_term
    p_value = float(1 - chi2.cdf(lr_stat, df=1))
    reject = lr_stat > _CRIT_1DF

    return KupiecResult(
        n=n,
        x=x,
        expected=n * p,
        breach_rate=pi_hat,
        lr_stat=float(lr_stat),
        p_value=p_value,
        reject=bool(reject),
    )


def christoffersen_independence(breaches: np.ndarray) -> ChristoffersenResult:
    """Christoffersen (1998) independence test on a 0/1 breach indicator series."""
    b = np.asarray(breaches).astype(int)
    if b.ndim != 1 or len(b) < 2:
        raise ValueError("breaches must be a 1-D sequence with length >= 2")

    prev, curr = b[:-1], b[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    total = n00 + n01 + n10 + n11
    pi = (n01 + n11) / total if total > 0 else 0.0

    ln_term = (
        _safe_log_term(n00 + n10, 1 - pi)
        + _safe_log_term(n01 + n11, pi)
        - _safe_log_term(n00, 1 - pi01)
        - _safe_log_term(n01, pi01)
        - _safe_log_term(n10, 1 - pi11)
        - _safe_log_term(n11, pi11)
    )
    lr_stat = -2.0 * ln_term
    p_value = float(1 - chi2.cdf(lr_stat, df=1))
    reject = lr_stat > _CRIT_1DF

    return ChristoffersenResult(lr_stat=float(lr_stat), p_value=p_value, reject=bool(reject))


def conditional_coverage(
    kupiec: KupiecResult, christoffersen: ChristoffersenResult
) -> ConditionalCoverageResult:
    """Combined likelihood-ratio test: LR_cc = LR_pof + LR_ind ~ chi2(2)."""
    lr_stat = kupiec.lr_stat + christoffersen.lr_stat
    p_value = float(1 - chi2.cdf(lr_stat, df=2))
    reject = lr_stat > _CRIT_2DF
    return ConditionalCoverageResult(lr_stat=float(lr_stat), p_value=p_value, reject=bool(reject))


def basel_zone(x: int) -> tuple[str, int]:
    """Basel traffic-light zone for breach count x over the most recent window."""
    if x < 0:
        raise ValueError("x must be non-negative")
    if x <= 4:
        zone = "green"
    elif x <= 9:
        zone = "yellow"
    else:
        zone = "red"
    return zone, x
