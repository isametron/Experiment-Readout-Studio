"""Segments: BH-corrected, exploratory, never silently dropped."""

import pytest
from scipy import stats

from readout.metrics import compare_arms
from readout.schema import ArmSummary, ExperimentData, NotApplicable, SegmentResult
from readout.segments import heterogeneity_tests, segment_effects
from sim.simulate import simulate_experiment, simulate_segmented_experiment

N_RUNS = 300


def _by_level(results):
    return {r.level: r for r in results}


def test_finds_the_one_segment_with_a_real_effect():
    effects = {"a": 0.3, "b": 0.0, "c": 0.0, "d": 0.0, "e": 0.0}
    exp = simulate_segmented_experiment(n=20_000, effect_by_level=effects, seed=0)
    results = _by_level(segment_effects(exp, "y", "treatment"))
    assert results["a"].effect.significant
    assert results["a"].effect.abs_ci[0] <= 0.3 <= results["a"].effect.abs_ci[1]
    for r in results.values():
        assert r.effect.p_adjusted >= r.effect.p_value  # BH only makes p larger


def test_global_null_false_discovery_rate_is_controlled():
    # With no real effect anywhere, any flagged level is a false discovery.
    # BH then controls the chance of one or more flags at alpha = 5%.
    effects = {level: 0.0 for level in "abcdefghij"}
    runs_with_a_flag = 0
    for seed in range(N_RUNS):
        exp = simulate_segmented_experiment(n=4000, effect_by_level=effects, seed=seed)
        results = segment_effects(exp, "y", "treatment")
        runs_with_a_flag += any(r.effect.significant for r in results)
    assert runs_with_a_flag / N_RUNS <= 0.07


def test_unadjusted_testing_flags_far_more_often_under_the_null():
    effects = {level: 0.0 for level in "abcdefghij"}
    raw = bh = 0
    for seed in range(N_RUNS):
        exp = simulate_segmented_experiment(n=4000, effect_by_level=effects, seed=seed)
        results = segment_effects(exp, "y", "treatment")
        raw += any(r.effect.p_value < 0.05 for r in results)
        bh += any(r.effect.significant for r in results)
    assert raw / N_RUNS > 0.25  # expected about 1 - 0.95^10 = 40%
    assert raw > bh


def test_small_levels_are_reported_as_not_tested():
    exp = simulate_experiment(n=2000, seed=1)
    df = exp.df.copy()
    df["segment"] = "big"
    df.loc[df.index[:50], "segment"] = "tiny"
    segmented = ExperimentData(
        name="sim",
        level="user",
        df=df,
        arm_col="arm",
        control_arm="control",
        intended_allocation=exp.intended_allocation,
        metrics=["y"],
        segments=["segment"],
    )
    results = _by_level(segment_effects(segmented, "y", "treatment"))
    assert results["tiny"].effect is None
    assert "not tested" in results["tiny"].note
    assert results["big"].effect is not None


def test_no_segment_columns_is_not_applicable():
    exp = simulate_experiment(n=1000, seed=2)
    result = segment_effects(exp, "y", "treatment")
    assert isinstance(result, NotApplicable)


# ---- heterogeneity (Cochran's Q) ----


def _q_test(exp):
    return heterogeneity_tests(segment_effects(exp, "y", "treatment"))[0]


def test_equal_effects_give_about_five_percent_false_heterogeneity():
    # Same real effect (0.2) in every level: Q should reject about 5% of the time.
    effects = dict.fromkeys("abcd", 0.2)
    rejections = sum(
        _q_test(simulate_segmented_experiment(n=4000, effect_by_level=effects, seed=s)).p_value
        < 0.05
        for s in range(N_RUNS)
    )
    assert 0.02 <= rejections / N_RUNS <= 0.08


def test_real_heterogeneity_is_detected():
    effects = {"a": 0.0, "b": 0.0, "c": 0.4, "d": 0.4}
    h = _q_test(simulate_segmented_experiment(n=20_000, effect_by_level=effects, seed=7))
    assert h.significant
    assert h.dof == 3


def test_q_matches_hand_calculation():
    # Two levels with effects 1 and 3, both SE 1: dbar = 2, Q = 1 + 1 = 2.
    cells = [
        SegmentResult(
            "dim", "a", 100, 100, compare_arms(ArmSummary(1, 0.5, 100), ArmSummary(0, 0.5, 100))
        ),
        SegmentResult(
            "dim", "b", 100, 100, compare_arms(ArmSummary(3, 0.5, 100), ArmSummary(0, 0.5, 100))
        ),
    ]
    h = heterogeneity_tests(cells)[0]
    assert h.q_stat == pytest.approx(2.0)
    assert h.p_value == pytest.approx(stats.chi2.sf(2.0, 1))
