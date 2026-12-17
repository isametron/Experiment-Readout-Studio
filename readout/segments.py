"""Segment cuts with Benjamini-Hochberg correction. Exploratory only.

Segment results never drive a ship decision. They answer "where might the
effect be bigger or smaller?", which is a question for the next experiment.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from readout.config import ALPHA, MIN_SEGMENT_UNITS
from readout.metrics import compare_arms, mean_summary
from readout.schema import (
    ExperimentData,
    HeterogeneityResult,
    NotApplicable,
    SegmentReport,
    SegmentResult,
)


def segment_effects(
    exp: ExperimentData,
    metric: str,
    treatment: str,
    alpha: float = ALPHA,
    min_units: int = MIN_SEGMENT_UNITS,
) -> list[SegmentResult] | NotApplicable:
    """Treatment vs control within every level of every segment dimension.

    The multiple-testing family is all tested levels of all dimensions for
    this one metric and treatment arm. With m tests and p-values sorted
    ascending p_(1) <= ... <= p_(m), Benjamini-Hochberg gives

        q_(i) = min over j >= i of  min(1, m * p_(j) / j)

    and a level is flagged when q < alpha. This keeps the expected share of
    false discoveries among the flagged levels at or below alpha.

    Levels with fewer than `min_units` units in either arm are reported
    as not tested, with a note, rather than dropped.
    """
    if not exp.segments:
        return NotApplicable("segments", f"{exp.name} has no segment columns")
    cells = [
        _segment_cell(exp, metric, treatment, dim, level, alpha, min_units)
        for dim in exp.segments
        for level in sorted(exp.df[dim].dropna().unique(), key=str)
    ]
    return _apply_bh(cells, alpha)


def _segment_cell(exp, metric, treatment, dim, level, alpha, min_units) -> SegmentResult:
    in_level = exp.df[dim] == level
    arms = exp.df[exp.arm_col]
    y_t = exp.df.loc[in_level & (arms == treatment), metric].to_numpy(dtype=float)
    y_c = exp.df.loc[in_level & (arms == exp.control_arm), metric].to_numpy(dtype=float)
    if min(y_t.size, y_c.size) < min_units:
        note = f"not tested: fewer than {min_units} units in an arm"
        return SegmentResult(dim, str(level), y_t.size, y_c.size, None, note)
    effect = compare_arms(mean_summary(y_t), mean_summary(y_c), alpha)
    return SegmentResult(dim, str(level), y_t.size, y_c.size, effect)


def _apply_bh(cells: list[SegmentResult], alpha: float) -> list[SegmentResult]:
    tested = [i for i, c in enumerate(cells) if c.effect is not None]
    if not tested:
        return cells
    p_values = [cells[i].effect.p_value for i in tested]
    _, q_values, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
    out = list(cells)
    for i, q in zip(tested, q_values, strict=True):
        effect = replace(cells[i].effect, p_adjusted=float(q), significant=bool(q < alpha))
        out[i] = replace(cells[i], effect=effect)
    return out


def heterogeneity_tests(
    levels: list[SegmentResult], alpha: float = ALPHA
) -> list[HeterogeneityResult]:
    """Cochran's Q test per dimension: does the effect differ across levels?

    A level being significant while another is not does NOT show that the
    two differ. This test asks the right question directly. For the k
    tested levels of one dimension, with effect d_i and standard error s_i:

        w_i  = 1 / s_i^2
        dbar = sum(w_i * d_i) / sum(w_i)       (precision-weighted mean)
        Q    = sum(w_i * (d_i - dbar)^2),      Q ~ chi2(k - 1) if all equal

    Levels are disjoint groups of units, so the d_i are independent.
    p-values are BH-adjusted across dimensions.
    """
    by_dim: dict[str, list[SegmentResult]] = {}
    for s in levels:
        if s.effect is not None:
            by_dim.setdefault(s.dimension, []).append(s)
    tests = [_cochran_q(dim, cells) for dim, cells in by_dim.items() if len(cells) >= 2]
    if not tests:
        return []
    _, q_values, _, _ = multipletests([t.p_value for t in tests], alpha=alpha, method="fdr_bh")
    return [
        replace(t, p_adjusted=float(q), significant=bool(q < alpha))
        for t, q in zip(tests, q_values, strict=True)
    ]


def _cochran_q(dimension: str, cells: list[SegmentResult]) -> HeterogeneityResult:
    d = np.array([c.effect.abs_diff for c in cells])
    w = 1 / np.array([c.effect.abs_se for c in cells]) ** 2
    dbar = np.sum(w * d) / np.sum(w)
    q_stat = float(np.sum(w * (d - dbar) ** 2))
    dof = len(cells) - 1
    p_value = float(stats.chi2.sf(q_stat, dof))
    return HeterogeneityResult(dimension, len(cells), q_stat, dof, p_value, p_value, False)


def segment_report(
    exp: ExperimentData, metric: str, treatment: str, alpha: float = ALPHA
) -> SegmentReport | NotApplicable:
    """Per-level effects plus a heterogeneity test per dimension."""
    levels = segment_effects(exp, metric, treatment, alpha)
    if isinstance(levels, NotApplicable):
        return levels
    return SegmentReport(levels=levels, heterogeneity=heterogeneity_tests(levels, alpha))
