"""MDE and sample size, checked against simulated experiments."""

import numpy as np
import pytest

from readout.metrics import compare_arms, mean_summary
from readout.power import design_se, false_positive_risk, mde_from_se, sample_size
from sim.simulate import simulate_experiment

N_RUNS = 1000


def test_hand_calculation():
    # z_0.975 + z_0.8 = 1.95996 + 0.84162 = 2.80158
    assert mde_from_se(1.0) == pytest.approx(2.80158, abs=1e-4)
    # N = 2.80158^2 * 1 / (0.1^2 * 0.25) = 3139.5 -> 3140
    assert sample_size(mde=0.1, variance=1.0) == 3140


def test_power_at_the_mde_is_eighty_percent():
    # Plan for an effect of 0.1 (sigma 1), then simulate exactly that effect.
    n = sample_size(mde=0.1, variance=1.0)
    detected = 0
    for seed in range(N_RUNS):
        exp = simulate_experiment(n=n, true_effect=0.1, rho=0.0, seed=seed)
        r = compare_arms(
            mean_summary(exp.values("y", "treatment")), mean_summary(exp.values("y", "control"))
        )
        detected += r.significant and r.abs_diff > 0
    assert 0.76 <= detected / N_RUNS <= 0.84


def test_sample_size_and_mde_are_inverses():
    n = sample_size(mde=0.05, variance=2.0, treatment_share=0.3)
    se = design_se(variance=2.0, n_total=n, treatment_share=0.3)
    assert mde_from_se(se) == pytest.approx(0.05, rel=1e-3)


def test_unequal_split_and_variance_reduction_scale_n_as_expected():
    base = sample_size(mde=0.1, variance=1.0)
    skewed = sample_size(mde=0.1, variance=1.0, treatment_share=0.85)
    assert skewed / base == pytest.approx(1 / (4 * 0.85 * 0.15), rel=1e-3)
    reduced = sample_size(mde=0.1, variance=1.0, variance_reduction=0.5)
    assert reduced / base == pytest.approx(0.5, rel=1e-3)


def test_more_comparisons_need_more_users():
    assert sample_size(0.1, 1.0, n_comparisons=2) > sample_size(0.1, 1.0)


def test_design_se_matches_realised_se():
    exp = simulate_experiment(n=20_000, rho=0.0, seed=0)
    r = compare_arms(
        mean_summary(exp.values("y", "treatment")), mean_summary(exp.values("y", "control"))
    )
    assert r.abs_se == pytest.approx(design_se(1.0, 20_000), rel=0.03)
    assert np.isfinite(r.abs_se)


def test_false_positive_risk_matches_kohavi_table():
    # Kohavi, Deng & Vermeer (2022), table of success rates: alpha 0.05, power 80%.
    assert false_positive_risk(0.08) == pytest.approx(0.264, abs=1e-3)
    assert false_positive_risk(0.33) == pytest.approx(0.059, abs=1e-3)


def test_false_positive_risk_by_simulation():
    # 10% of ideas work (effect at the MDE), the rest do nothing.
    rng = np.random.default_rng(0)
    real = rng.random(200_000) < 0.10
    z = rng.normal(np.where(real, mde_from_se(1.0), 0.0), 1.0)
    wins = z > 1.959964
    assert np.mean(~real[wins]) == pytest.approx(false_positive_risk(0.10), abs=0.01)
