"""Sequential testing: looking at results more than once without cheating.

A fixed-horizon test is valid only if read once. Reading it every day and
stopping at the first p < 0.05 inflates the false-positive rate well above
5%. Two fixes are implemented here:

1. Group sequential test (GST) with O'Brien-Fleming-type alpha spending
   (Lan & DeMets, 1983). Plan a few looks in advance; early looks need
   very strong evidence, the last look needs about the usual z = 2.
2. Mixture SPRT (mSPRT), an always-valid p-value (Robbins, 1970;
   Johari, Pekelis, Koomen & Walsh, 2022, used by Optimizely). It stays
   valid however often you look, at the cost of power.

Both work on the same two inputs per look: the estimated difference and
the variance of that estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from readout.config import ALPHA
from readout.power import mde_from_se
from readout.schema import CheckpointData, NotApplicable

MAX_BOUNDARY = 40.0  # stands in for "cannot reject yet" when ~0 alpha is spent


def naive_pvalues(diff: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Fixed-horizon two-sided p-value at every look: p = 2 * (1 - Phi(|diff| / sqrt(var)))."""
    return 2 * stats.norm.sf(np.abs(diff) / np.sqrt(var))


# ---- group sequential test ----


def obf_spending(t: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Total two-sided alpha spent by information fraction t (O'Brien-Fleming type).

    Each side gets alpha/2, spent with the Lan-DeMets O'Brien-Fleming function

        alpha_side(t) = 2 - 2 * Phi( z_(1 - alpha/4) / sqrt(t) )

    so the total is 2 * alpha_side(t), which equals alpha at t = 1. Almost
    nothing is spent early (t small), so the final look keeps nearly the
    full alpha. This is the convention behind the published tables
    (Jennison & Turnbull 2000; R gsDesign sfLDOF).
    """
    z = stats.norm.isf(alpha / 4)
    return 4 * stats.norm.sf(z / np.sqrt(t))  # sf, not 1 - cdf: early values are ~1e-20


def gst_boundaries(
    info_fractions: np.ndarray, alpha: float = ALPHA, grid_size: int = 401
) -> np.ndarray:
    """z-boundaries c_1..c_K for looks at increasing information fractions.

    Information fraction t_k = Var(estimate at the end) / Var(estimate at
    look k), so t_K = 1. Under H0 the score S_k = Z_k * sqrt(t_k) is a sum
    of independent normal increments with Var(S_k - S_(k-1)) = t_k - t_(k-1).

    c_k is chosen so the chance of FIRST crossing at look k equals the
    alpha budgeted for it:

        P(|Z_j| < c_j for j < k, |Z_k| >= c_k) = alpha(t_k) - alpha(t_(k-1))

    That chance is computed by tracking, on a grid, the density of S among
    experiments that have not stopped yet (recursive numerical integration,
    Armitage, McPherson & Rowe, 1969).
    """
    t = np.asarray(info_fractions, dtype=float)
    if np.any(np.diff(t) <= 0) or t[0] <= 0:
        raise ValueError("information fractions must be positive and strictly increasing")
    spent = obf_spending(t, alpha)

    bounds = [min(stats.norm.isf(spent[0] / 2), MAX_BOUNDARY)]
    s, density = _first_look_density(bounds[0], t[0], grid_size)
    for k in range(1, len(t)):
        sd = np.sqrt(t[k] - t[k - 1])
        weighted = density * _trapezoid_weights(s)
        target = spent[k] - spent[k - 1]
        args = (s, weighted, np.sqrt(t[k]), sd, target)
        if _excess_crossing(MAX_BOUNDARY, *args) >= 0:  # ~no alpha left to spend at this look
            c = MAX_BOUNDARY
        else:
            c = optimize.brentq(_excess_crossing, 0.1, MAX_BOUNDARY, args=args)
        bounds.append(c)
        s, density = _propagate(s, weighted, c * np.sqrt(t[k]), sd, grid_size)
    return np.array(bounds)


def _excess_crossing(c, s, weighted, sqrt_t, sd, target):
    """P(first crossing at this look with boundary c) minus the alpha budgeted for it.

    A path at S = s last look moves to N(s, sd^2) and crosses if it ends
    outside (-c sqrt(t), c sqrt(t)). Summing over the grid of surviving
    paths (weighted by their density) gives the crossing probability.
    """
    edge = c * sqrt_t
    p_out = special.ndtr((-edge - s) / sd) + special.ndtr((s - edge) / sd)
    return np.sum(weighted * p_out) - target


def _first_look_density(c: float, t1: float, grid_size: int):
    s = np.linspace(-c * np.sqrt(t1), c * np.sqrt(t1), grid_size)
    return s, stats.norm.pdf(s, scale=np.sqrt(t1))


def _propagate(s, weighted, edge, sd, grid_size):
    """Density of S at the next look, for paths still inside (-edge, edge)."""
    s_next = np.linspace(-edge, edge, grid_size)
    u = (s_next[:, None] - s[None, :]) / sd
    kernel = np.exp(-0.5 * u**2) / (sd * np.sqrt(2 * np.pi))  # normal pdf, written out for speed
    return s_next, kernel @ weighted


def _trapezoid_weights(s: np.ndarray) -> np.ndarray:
    w = np.full(s.size, s[1] - s[0])
    w[[0, -1]] /= 2
    return w


# ---- mixture SPRT / always-valid inference ----


def msprt_statistic(diff: np.ndarray, var: np.ndarray, tau2: float) -> np.ndarray:
    """Normal-mixture likelihood ratio for H0: true difference = 0.

    Johari et al. (2022), Eq. 7: Lambda = integral of L(theta) / L(0) over a
    mixing distribution H on theta. With the estimate D ~ N(theta, V) and
    H = N(0, tau^2), the integral is the ratio of two normal densities
    (D's marginal under H over D's density under H0):

        Lambda = N(D; 0, V + tau^2) / N(D; 0, V)
               = sqrt(V / (V + tau^2)) * exp( tau^2 D^2 / (2 V (V + tau^2)) )

    Under H0, Lambda is a martingale with mean 1, so by Ville's inequality
    P(Lambda ever reaches 1/alpha) <= alpha, however often we look (Eq. 8).
    """
    return np.sqrt(var / (var + tau2)) * np.exp(tau2 * diff**2 / (2 * var * (var + tau2)))


def always_valid_pvalues(diff: np.ndarray, var: np.ndarray, tau2: float) -> np.ndarray:
    """Always-valid p-value: the smallest alpha whose test has rejected by look k.

        p_k = min(1, min over j <= k of 1 / Lambda_j)

    (Johari et al. 2022, Thm 4.2). It never goes up. Reject when p_k <= alpha.
    """
    return np.minimum.accumulate(np.minimum(1.0, 1 / msprt_statistic(diff, var, tau2)))


def confidence_sequence(
    diff: np.ndarray, var: np.ndarray, tau2: float, alpha: float = ALPHA
) -> tuple[np.ndarray, np.ndarray]:
    """Intervals that contain the true difference at ALL looks with prob >= 1 - alpha.

    They are the values theta0 not rejected by the mixture test at this
    look (Johari et al. 2022, Prop 4.5), i.e. Lambda(D - theta0) < 1/alpha,
    which solves to

        D +/- sqrt( V (V + tau^2) / tau^2 * ( log((V + tau^2) / V) + 2 log(1/alpha) ) )
    """
    half = np.sqrt(var * (var + tau2) / tau2 * (np.log((var + tau2) / var) + 2 * np.log(1 / alpha)))
    return diff - half, diff + half


def first_crossing(flags: np.ndarray, confirm: int = 1) -> int | None:
    """Index of the look where the boundary has been crossed `confirm` looks in a row.

    confirm=1 stops at the first crossing. confirm=2 waits one more look
    before stopping, which protects against a single bad data point (a
    telemetry glitch). It can only reject less often, so the error
    guarantee of the underlying test still holds.
    """
    flags = np.asarray(flags, dtype=bool)
    if flags.size < confirm:
        return None
    runs = np.convolve(flags, np.ones(confirm, dtype=int), mode="valid") == confirm
    hits = np.flatnonzero(runs)
    return int(hits[0]) + confirm - 1 if hits.size else None


def mixture_variance(final_var: float, alpha: float = ALPHA) -> float:
    """tau^2 for the mSPRT: the squared MDE of the planned test.

    Johari et al. (2022, Sec. 5.4) set the mixing variance to the variance
    of the effects you expect; a wrong guess by 10x costs under 5% power.
    We centre it on the effect the full-length test is powered to detect.
    """
    return mde_from_se(np.sqrt(final_var), alpha) ** 2


# ---- replaying checkpoint data ----

METHODS = ("naive", "gst", "msprt")


def series_crossings(rows: pd.DataFrame, alpha: float = ALPHA) -> dict:
    """Read one series at every look under each method.

    rows: one series in CheckpointData format, sorted by time. The last look
    is treated as the planned end. Information fraction uses sample size,
    t_k = n_k / n_K with n = 1 / (1/n_c + 1/n_t); looks that add no users
    are dropped because they carry no new information.

    Returns look times, z-scores, the GST and naive z-boundaries, and per method a
    boolean array: did the statistic cross that method's boundary at each look?
    """
    rows = _informative_looks(rows)
    diff = (rows["mean_t"] - rows["mean_c"]).to_numpy()
    var = (rows["var_t"] / rows["count_t"] + rows["var_c"] / rows["count_c"]).to_numpy()
    n_eff = 1 / (1 / rows["count_c"] + 1 / rows["count_t"]).to_numpy()
    bounds = gst_boundaries(n_eff / n_eff[-1], alpha)
    crossed = {
        "naive": naive_pvalues(diff, var) < alpha,
        "gst": np.abs(diff / np.sqrt(var)) >= bounds,
        "msprt": always_valid_pvalues(diff, var, mixture_variance(var[-1], alpha)) <= alpha,
    }
    times = rows["time"].to_numpy()
    return {
        "times": times,
        "z": diff / np.sqrt(var),
        "gst_bounds": bounds,
        "naive_bound": stats.norm.isf(alpha / 2),
        "crossed": crossed,
    }


def stopping_record(c: dict, alpha: float = ALPHA, confirm: int = 1) -> dict:
    """When (if ever) each method stops, and in which direction."""
    times, z = c["times"], c["z"]
    out = {"confirm": confirm, "n_looks": len(times), "duration": times[-1], "final_z": z[-1]}
    out["fixed_significant"] = bool(abs(z[-1]) >= stats.norm.isf(alpha / 2))
    for method, flags in c["crossed"].items():
        k = first_crossing(flags, confirm)
        out[f"{method}_stop"] = None if k is None else times[k]
        out[f"{method}_sign"] = 0 if k is None else int(np.sign(z[k]))
    return out


def _informative_looks(rows: pd.DataFrame) -> pd.DataFrame:
    n_eff = 1 / (1 / rows["count_c"] + 1 / rows["count_t"])
    keep = n_eff > n_eff.cummax().shift(fill_value=0)
    return rows[keep.to_numpy()].reset_index(drop=True)


def replay_all(
    data: CheckpointData, alpha: float = ALPHA, confirms: tuple[int, ...] = (1, 2)
) -> pd.DataFrame:
    """One row per series and confirmation setting."""
    records = []
    for key, rows in data.series():
        key = key if isinstance(key, tuple) else (key,)
        ids = dict(zip(data.id_cols, key, strict=True))
        c = series_crossings(rows, alpha)
        records += [ids | stopping_record(c, alpha, k) for k in confirms]
    return pd.DataFrame(records)


def replay_summary(replay: pd.DataFrame) -> pd.DataFrame:
    """_summary_one for each confirmation setting, stacked."""
    parts = [_summary_one(part) for _, part in replay.groupby("confirm", sort=True)]
    return pd.concat(parts, ignore_index=True)


def _summary_one(replay: pd.DataFrame) -> pd.DataFrame:
    """Per method: how often it declares a result, how early, how often wrongly.

    "Not confirmed" = the method declared a result but the single read at
    the planned end is not significant in that direction. For naive peeking
    these are mostly false alarms; for GST and mSPRT they should be rare.
    """
    final_sign = np.where(replay["fixed_significant"], np.sign(replay["final_z"]), 0)
    rows = []
    for method in METHODS:
        stopped = replay[f"{method}_stop"].notna()
        confirmed = stopped & (replay[f"{method}_sign"] == final_sign)
        share_of_run = replay.loc[stopped, f"{method}_stop"] / replay.loc[stopped, "duration"]
        rows.append(
            {
                "method": method,
                "confirm": int(replay["confirm"].iloc[0]),
                "series": len(replay),
                "declared": int(stopped.sum()),
                "not_confirmed_at_end": int((stopped & ~confirmed).sum()),
                "median_stop_share_of_run": float(share_of_run.median()) if stopped.any() else None,
            }
        )
    rows.append(
        {
            "method": "fixed",
            "confirm": int(replay["confirm"].iloc[0]),
            "series": len(replay),
            "declared": int(replay["fixed_significant"].sum()),
            "not_confirmed_at_end": 0,
            "median_stop_share_of_run": 1.0,
        }
    )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ReplayReport:
    """Everything the peeking memo, the app and the BI export show."""

    name: str
    replay: pd.DataFrame  # one row per series x confirmation setting
    summary: pd.DataFrame  # one row per method x confirmation setting
    dropped: list[NotApplicable]  # series that could not be replayed, with reasons
    n_experiments: int
    n_series: int


def run_replay(
    data: CheckpointData, dropped: list[NotApplicable], alpha: float = ALPHA
) -> ReplayReport:
    """Replay every series with and without a confirmation look."""
    replay = replay_all(data, alpha, confirms=(1, 2))
    n_series = int((replay["confirm"] == 1).sum())
    n_experiments = int(data.df[data.id_cols[0]].nunique())
    return ReplayReport(data.name, replay, replay_summary(replay), dropped, n_experiments, n_series)
