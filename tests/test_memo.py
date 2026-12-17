"""The memo is formatting only: check it shows what the readout decided."""

from readout.memo import render_memo
from readout.pipeline import ReadoutSpec, run_readout
from sim.simulate import simulate_experiment, simulate_segmented_experiment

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
