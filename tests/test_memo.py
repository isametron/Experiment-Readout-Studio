"""The memo is formatting only: check it shows what the readout decided."""

import pandas as pd

from readout.memo import render_memo, render_replay_memo
from readout.pipeline import ReadoutSpec, run_readout
from readout.schema import CheckpointData, NotApplicable
from readout.sequential import run_replay
from sim.simulate import simulate_checkpoints, simulate_experiment, simulate_segmented_experiment

SPEC = ReadoutSpec(
    primary_metric="y",
    min_practical_lift=0.02,
    guardrails={"y": {"margin": 0.02, "margin_type": "relative"}},
    question="Does the new checkout increase order value?",
)


def test_memo_leads_with_question_and_decision():
    readout = run_readout(simulate_experiment(n=20_000, true_effect=0.5, seed=0), SPEC)
    memo = render_memo(readout)
    assert (
        memo.index("Does the new checkout") < memo.index("## Decision") < memo.index("## Evidence")
    )
    assert "treatment vs control: **SHIP**" in memo
    for reason in readout.decisions["treatment"].reasons:
        assert reason in memo


def test_memo_states_not_applicable_reasons():
    memo = render_memo(run_readout(simulate_experiment(n=5000, seed=1), SPEC))
    assert "Not applicable: simulated has no segment columns" in memo


def test_memo_shows_where_the_effect_varies():
    effects = {"a": 0.0, "b": 0.0, "c": 0.6, "d": 0.6}
    exp = simulate_segmented_experiment(n=20_000, effect_by_level=effects, seed=2)
    memo = render_memo(run_readout(exp, SPEC))
    assert "**Exploratory.**" in memo
    assert "**treatment, by segment:**" in memo


def test_memo_has_no_template_leftovers():
    memo = render_memo(run_readout(simulate_experiment(n=5000, seed=3), SPEC))
    assert "{{" not in memo and "{%" not in memo


def test_replay_memo_reports_counts_and_dropped_reasons():
    data = CheckpointData(
        name="sim",
        df=pd.concat(
            simulate_checkpoints(n_looks=10, true_effect=e, seed=i).assign(series=i)
            for i, e in enumerate([0.0, 0.0, 0.2])
        ),
        id_cols=["series"],
    )
    dropped = [NotApplicable("series 9", "variance not recorded")]
    memo = render_replay_memo(run_replay(data, dropped))
    assert "3 series (treatment × metric) from 3 real experiments" in memo
    assert "- 1: variance not recorded" in memo
    assert "Naive peeking" in memo and "{{" not in memo
