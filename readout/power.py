"""Power, sample size and minimum detectable effect (MDE).

Two uses:
- Before a test: how many users do we need to detect a given lift?
- After a test: what was the smallest effect this test could reliably
  detect? An INCONCLUSIVE result only means "no effect" if the test could
  have seen one. (This is not post-hoc power on the observed effect,
  which is misleading; it is the design sensitivity of the test that ran.)
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from readout.config import ALPHA

DEFAULT_POWER = 0.80


def _z_total(alpha: float, power: float, n_comparisons: int) -> float:
    """z_(1 - alpha / (2m)) + z_(power)."""
    return stats.norm.ppf(1 - alpha / (2 * n_comparisons)) + stats.norm.ppf(power)


def mde_from_se(
    se: float, alpha: float = ALPHA, power: float = DEFAULT_POWER, n_comparisons: int = 1
) -> float:
    """Smallest absolute effect detected with the given power.

        MDE = (z_(1 - alpha/(2m)) + z_power) * SE(diff)

    A true effect of exactly MDE gives z ~ N(z_crit + z_power, 1), which
    exceeds z_crit with probability `power` (ignoring the tiny chance of
    crossing the opposite boundary).
    """
    return float(_z_total(alpha, power, n_comparisons) * se)


def design_se(
    variance: float, n_total: int, treatment_share: float = 0.5, variance_reduction: float = 0.0
) -> float:
    """Standard error of the difference for a planned test.

        SE = sqrt( s^2 (1 - r) * (1 / (N p) + 1 / (N (1 - p))) )

    s^2 is the per-user variance of the metric, N the total users, p the
    treatment share and r the share of variance CUPED is expected to remove.
    """
    p = treatment_share
    per_user = variance * (1 - variance_reduction)
    return float(np.sqrt(per_user * (1 / (n_total * p) + 1 / (n_total * (1 - p)))))


def sample_size(
    mde: float,
    variance: float,
    treatment_share: float = 0.5,
    alpha: float = ALPHA,
    power: float = DEFAULT_POWER,
    variance_reduction: float = 0.0,
    n_comparisons: int = 1,
) -> int:
    """Total users needed to detect an absolute effect `mde`.

    Solving MDE = z_total * SE for N gives

        N = z_total^2 * s^2 (1 - r) / (MDE^2 * p (1 - p))

    An 85/15 split needs 1 / (4 * 0.85 * 0.15) = 1.96 times the users of a
    50/50 split; removing a share r of the variance cuts N by the same share.
    """
    p = treatment_share
    z = _z_total(alpha, power, n_comparisons)
    n = z**2 * variance * (1 - variance_reduction) / (mde**2 * p * (1 - p))
    return int(np.ceil(n))


def false_positive_risk(prior: float, alpha: float = ALPHA, power: float = DEFAULT_POWER) -> float:
    """Chance that a statistically significant win is not a real win.

    Kohavi, Deng & Vermeer (2022), "A/B Testing Intuition Busters", using
    Bayes' rule with prior = share of tested ideas that truly work:

        FPR = (alpha/2)(1 - prior) / ( (alpha/2)(1 - prior) + power * prior )

    alpha/2 because only a significant result in the good direction counts
    as a win. With alpha 0.05 and 80% power: prior 8% (Airbnb search) gives
    26%, prior 33% (Microsoft) gives about 6%.
    """
    false_wins = (alpha / 2) * (1 - prior)
    return float(false_wins / (false_wins + power * prior))
