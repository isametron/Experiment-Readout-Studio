"""Fills the memo template from a Readout.

Formatting only: every number shown comes from the Readout that
readout.pipeline produced. Nothing is computed here.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from readout.config import DATASET_NOTES
from readout.pipeline import Readout
from readout.schema import NotApplicable
from readout.sequential import ReplayReport

TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"


def pct(x: float, digits: int = 1) -> str:
    """0.0425 -> '+4.3%'."""
    return f"{x:+.{digits}%}"


def pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _environment() -> Environment:
    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["pct"] = pct
    env.filters["pval"] = pval
    return env


def render_memo(readout: Readout) -> str:
    """Return the one-page ship/don't-ship memo as Markdown."""
    template = _environment().get_template("memo.md.j2")
    return template.render(
        r=readout,
        n_arms=len(readout.primary),
        cuped_na=_na_reason(readout.cuped),
        segments_na=_na_reason(readout.segments),
        varying=_varying_dimensions(readout),
        n_segments_tested=_n_tested(readout),
        notes=DATASET_NOTES.get(readout.experiment, []),
        sens_power=_first(readout.sensitivity).power,
        fpr=_first(readout.sensitivity).false_positive_risk,
        tiny_p=all(e.p_adjusted < 0.001 for e in readout.primary.values()),
    )


def _first(by_arm: dict):
    """Power and false-positive risk are the same for every arm; show them once."""
    return next(iter(by_arm.values()))


def _na_reason(result) -> str:
    return result.reason if isinstance(result, NotApplicable) else ""


def _varying_dimensions(readout: Readout) -> list[tuple[str, object, list]]:
    """(arm, HeterogeneityResult, levels) for dimensions where the effect varies."""
    if isinstance(readout.segments, NotApplicable):
        return []
    out = []
    for arm, report in readout.segments.items():
        for h in report.heterogeneity:
            if h.significant:
                levels = [s for s in report.levels if s.dimension == h.dimension and s.effect]
                out.append((arm, h, levels))
    return out


def _n_tested(readout: Readout) -> int:
    if isinstance(readout.segments, NotApplicable):
        return 0
    reports = readout.segments.values()
    return sum(s.effect is not None for report in reports for s in report.levels)


def render_replay_memo(report: ReplayReport) -> str:
    """Return the peeking-replay memo (ASOS) as Markdown."""
    by = {(row.method, row.confirm): row for row in report.summary.itertuples(index=False)}
    reasons = Counter(d.reason for d in report.dropped)
    template = _environment().get_template("replay.md.j2")
    return template.render(rep=report, by=by, reasons=reasons)
