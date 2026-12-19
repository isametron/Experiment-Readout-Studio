"""Flatten a Readout into tidy tables for the app and the BI export.

Reshaping only: every value is copied from the Readout, nothing is
computed. One row per (dataset, arm, metric, kind), so Tableau or
Power BI can filter and chart without calculated fields.
"""

from __future__ import annotations

import pandas as pd

from readout.pipeline import Readout
from readout.schema import EffectResult, NotApplicable


def readout_tables(readout: Readout) -> dict[str, pd.DataFrame]:
    """Return the readout as named DataFrames, each with a `dataset` column."""
    tables = {
        "decisions": _decisions(readout),
        "effects": _effects(readout),
        "guardrails": _guardrails(readout),
        "srm": _srm(readout),
        "segments": _segments(readout),
        "heterogeneity": _heterogeneity(readout),
        "sensitivity": _sensitivity(readout),
        "not_applicable": _not_applicable(readout),
    }
    for df in tables.values():
        df.insert(0, "dataset", readout.experiment)
    return tables


def _effect_row(e: EffectResult) -> dict:
    return {
        "control_estimate": e.control_estimate,
        "treatment_estimate": e.treatment_estimate,
        "n_control": e.n_control,
        "n_treatment": e.n_treatment,
        "abs_diff": e.abs_diff,
        "abs_ci_low": e.abs_ci[0],
        "abs_ci_high": e.abs_ci[1],
        "rel_lift": e.rel_lift,
        "rel_ci_low": e.rel_ci[0],
        "rel_ci_high": e.rel_ci[1],
        "ci_level": e.ci_level,
        "p_value": e.p_value,
        "p_adjusted": e.p_adjusted,
        "significant": e.significant,
    }


def _decisions(r: Readout) -> pd.DataFrame:
    rows = [
        {"arm": arm, "decision": d.label, "reasons": " | ".join(d.reasons)}
        for arm, d in r.decisions.items()
    ]
    return pd.DataFrame(rows)


def _effects(r: Readout) -> pd.DataFrame:
    metric = r.spec.primary_metric
    rows = [
        {"arm": arm, "metric": metric, "kind": "raw", **_effect_row(e)}
        for arm, e in r.primary.items()
    ]
    if not isinstance(r.cuped, NotApplicable):
        rows += [
            {
                "arm": arm,
                "metric": metric,
                "kind": "cuped",
                **_effect_row(c.adjusted),
                "variance_reduction": c.variance_reduction,
            }
            for arm, c in r.cuped.items()
        ]
    return pd.DataFrame(rows)


def _guardrails(r: Readout) -> pd.DataFrame:
    rows = [
        {
            "arm": arm,
            "metric": g.metric,
            "margin": g.margin,
            "margin_type": g.margin_type,
            "estimate": g.estimate,
            "lower_bound": g.lower_bound,
            "p_value": g.p_value,
            "status": g.status,
        }
        for arm, gs in r.guardrails.items()
        for g in gs
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "arm",
            "metric",
            "margin",
            "margin_type",
            "estimate",
            "lower_bound",
            "p_value",
            "status",
        ],
    )


def _srm(r: Readout) -> pd.DataFrame:
    rows = [
        {
            "arm": arm,
            "observed": n,
            "expected": r.srm.expected[arm],
            "chi2": r.srm.chi2,
            "p_value": r.srm.p_value,
            "passed": r.srm.passed,
        }
        for arm, n in r.srm.observed.items()
    ]
    return pd.DataFrame(rows)


def _segments(r: Readout) -> pd.DataFrame:
    if isinstance(r.segments, NotApplicable):
        return pd.DataFrame(columns=["arm", "dimension", "level"])
    rows = []
    for arm, report in r.segments.items():
        for s in report.levels:
            row = {"arm": arm, "dimension": s.dimension, "level": s.level, "note": s.note}
            if s.effect is not None:
                row |= _effect_row(s.effect)
            rows.append(row)
    return pd.DataFrame(rows)


def _heterogeneity(r: Readout) -> pd.DataFrame:
    if isinstance(r.segments, NotApplicable):
        return pd.DataFrame(columns=["arm", "dimension"])
    rows = [
        {
            "arm": arm,
            "dimension": h.dimension,
            "n_levels": h.n_levels,
            "q_stat": h.q_stat,
            "dof": h.dof,
            "p_value": h.p_value,
            "p_adjusted": h.p_adjusted,
            "effect_varies": h.significant,
        }
        for arm, report in r.segments.items()
        for h in report.heterogeneity
    ]
    return pd.DataFrame(rows)


def _sensitivity(r: Readout) -> pd.DataFrame:
    """One row per arm and assumed prior success rate."""
    rows = [
        {
            "arm": arm,
            "mde_abs": s.mde_abs,
            "mde_rel": s.mde_rel,
            "power": s.power,
            "prior_success_rate": prior,
            "false_positive_risk": risk,
        }
        for arm, s in r.sensitivity.items()
        for prior, risk in s.false_positive_risk.items()
    ]
    return pd.DataFrame(rows)


def _not_applicable(r: Readout) -> pd.DataFrame:
    rows = [
        {"feature": result.feature, "reason": result.reason}
        for result in (r.cuped, r.segments)
        if isinstance(result, NotApplicable)
    ]
    return pd.DataFrame(rows, columns=["feature", "reason"])
