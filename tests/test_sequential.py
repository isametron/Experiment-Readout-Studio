"""Sequential tests: boundaries, and error rates under repeated looks."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from readout.schema import CheckpointData
from readout.sequential import (
    always_valid_pvalues,
    confidence_sequence,
    first_crossing,
    gst_boundaries,
    mixture_variance,
    msprt_statistic,
    naive_pvalues,
    obf_spending,
    replay_all,
    replay_summary,
    series_crossings,
)
from sim.simulate import simulate_checkpoints

N_RUNS = 1000
N_LOOKS = 20
# Looks are planned in advance (equal batches), so the boundaries are solved once.
PLANNED_BOUNDS = gst_boundaries(np.arange(1, N_LOOKS + 1) / N_LOOKS)


def _diff_var(cp):
    diff = (cp["mean_t"] - cp["mean_c"]).to_numpy()
    var = (cp["var_t"] / cp["count_t"] + cp["var_c"] / cp["count_c"]).to_numpy()
    return diff, var


# ---- GST boundaries ----


def test_single_look_is_the_usual_196():
    assert gst_boundaries([1.0])[0] == pytest.approx(1.95996, abs=1e-4)


def test_first_boundary_has_closed_form():
    # Only one look so far, so P(|Z| >= c1) = alpha(t1) gives c1 = z_(1 - alpha(t1) / 2).
    c1 = gst_boundaries([0.25, 1.0])[0]
    assert c1 == pytest.approx(stats.norm.isf(obf_spending(0.25) / 2), abs=1e-6)


def test_matches_published_five_look_boundaries():
    # Jennison & Turnbull (2000), Lan-DeMets O'Brien-Fleming, K = 5, alpha = 0.05 two-sided.
    published = [4.877, 3.357, 2.680, 2.290, 2.031]
    assert gst_boundaries(np.arange(1, 6) / 5) == pytest.approx(published, abs=2e-3)


def test_alpha_spent_at_each_look_matches_multivariate_normal():
    # Independent check: Z_k are jointly normal with corr(Z_j, Z_k) = sqrt(t_j / t_k).
    t = np.array([0.2, 0.45, 0.7, 1.0])
    bounds = gst_boundaries(t)
    corr = np.sqrt(np.minimum.outer(t, t) / np.maximum.outer(t, t))
    for k in range(len(t)):
        mvn = stats.multivariate_normal(mean=np.zeros(k + 1), cov=corr[: k + 1, : k + 1])
        p_inside = mvn.cdf(bounds[: k + 1], lower_limit=-bounds[: k + 1])
        assert 1 - p_inside == pytest.approx(obf_spending(t[k]), abs=5e-4)


def test_boundaries_shrink_towards_about_two():
    bounds = gst_boundaries(np.arange(1, 21) / 20)
    assert np.all(np.diff(bounds) < 0)
    assert 1.96 < bounds[-1] < 2.15


def test_rejects_non_increasing_information():
    with pytest.raises(ValueError):
        gst_boundaries([0.5, 0.5, 1.0])


# ---- error rates with 20 looks ----


def _stops(cp, alpha=0.05, confirm=1):
    diff, var = _diff_var(cp)
    z = diff / np.sqrt(var)
    avp = always_valid_pvalues(diff, var, tau2=mixture_variance(var[-1]))
    naive = first_crossing(naive_pvalues(diff, var) < alpha, confirm) is not None
    gst = first_crossing(np.abs(z) >= PLANNED_BOUNDS, confirm) is not None
    msprt = first_crossing(avp <= alpha, confirm) is not None
    fixed = abs(z[-1]) >= stats.norm.ppf(1 - alpha / 2)
    return naive, gst, msprt, fixed


def _rates(true_effect, confirm=1):
    results = np.array(
        [
            _stops(
                simulate_checkpoints(n_looks=N_LOOKS, true_effect=true_effect, seed=s),
                0.05,
                confirm,
            )
            for s in range(N_RUNS)
        ]
    )
    return dict(zip(["naive", "gst", "msprt", "fixed"], results.mean(axis=0), strict=True))


def test_peeking_inflates_false_positives_and_the_fixes_do_not():
    rates = _rates(true_effect=0.0)
    assert rates["naive"] > 0.15  # about 25% with 20 looks
    assert 0.03 <= rates["fixed"] <= 0.07
    assert 0.03 <= rates["gst"] <= 0.07
    assert rates["msprt"] <= 0.06  # always-valid: at most alpha, usually less


def test_gst_keeps_most_of_the_fixed_horizon_power_msprt_pays_more():
    # Effect sized for about 80% power with a single look at the end.
    se_end = np.sqrt(2 / (N_LOOKS * 500))
    rates = _rates(true_effect=2.8 * se_end)
    assert 0.74 <= rates["fixed"] <= 0.86
    assert rates["gst"] >= rates["fixed"] - 0.05
    assert rates["msprt"] < rates["gst"]


# ---- mSPRT pieces ----


def test_msprt_statistic_is_one_when_tau_is_zero_limit():
    assert msprt_statistic(np.array([0.3]), np.array([0.01]), tau2=1e-12)[0] == pytest.approx(1)


def test_always_valid_pvalues_never_increase():
    cp = simulate_checkpoints(seed=1)
    diff, var = _diff_var(cp)
    p = always_valid_pvalues(diff, var, tau2=mixture_variance(var[-1]))
    assert np.all(np.diff(p) <= 0)


def test_confidence_sequence_covers_truth_at_every_look():
    covered_throughout = 0
    for seed in range(300):
        diff, var = _diff_var(simulate_checkpoints(true_effect=0.05, seed=seed))
        low, high = confidence_sequence(diff, var, tau2=mixture_variance(var[-1]))
        covered_throughout += np.all((low <= 0.05) & (0.05 <= high))
    assert covered_throughout / 300 >= 0.94


def test_confidence_sequence_matches_the_test():
    # theta0 = 0 is outside the interval exactly when Lambda >= 1 / alpha.
    diff, var = np.array([0.0, 0.05, 0.1]), np.full(3, 0.0004)
    low, high = confidence_sequence(diff, var, tau2=0.002)
    rejects = msprt_statistic(diff, var, tau2=0.002) >= 20
    assert list((low > 0) | (high < 0)) == list(rejects)


def test_waiting_one_extra_look_keeps_error_control_and_most_power():
    null = _rates(true_effect=0.0, confirm=2)
    assert null["gst"] <= 0.06 and null["msprt"] <= 0.06
    alt = _rates(true_effect=2.8 * np.sqrt(2 / (N_LOOKS * 500)), confirm=2)
    assert alt["gst"] >= alt["fixed"] - 0.08


# ---- confirmation looks ----


def test_first_crossing_with_confirmation():
    flags = np.array([False, True, False, True, True, True])
    assert first_crossing(flags) == 1
    assert first_crossing(flags, confirm=2) == 4  # stops at the second look of the first pair
    assert first_crossing(flags, confirm=4) is None
    assert first_crossing(np.array([], dtype=bool)) is None


def test_a_single_glitched_look_stops_naive_but_not_confirmed_reads():
    cp = simulate_checkpoints(n_looks=20, seed=3)
    cp.loc[5, "mean_t"] += 0.5  # one corrupted checkpoint, z jumps to ~15
    c = series_crossings(cp)
    assert c["crossed"]["gst"][5]
    assert first_crossing(c["crossed"]["gst"], confirm=2) is None


# ---- replay on checkpoint data ----


def _checkpoint_data(effects):
    frames = [
        simulate_checkpoints(n_looks=15, true_effect=e, seed=i).assign(series=i)
        for i, e in enumerate(effects)
    ]
    return CheckpointData(name="sim", df=pd.concat(frames), id_cols=["series"])


def test_replay_stops_early_on_a_large_effect_in_the_right_direction():
    replay = replay_all(_checkpoint_data([-0.2, 0.2]), confirms=(1,))
    assert list(replay["gst_sign"]) == [-1, 1]
    assert (replay["gst_stop"] < replay["duration"]).all()
    assert replay["fixed_significant"].all()


def test_replay_summary_counts_unconfirmed_calls():
    replay = pd.DataFrame(
        {
            "confirm": 1,
            "duration": 10.0,
            "final_z": [3.0, 0.5, -3.0],
            "fixed_significant": [True, False, True],
            "naive_stop": [2.0, 3.0, 5.0],
            "naive_sign": [1, 1, 1],  # third called the wrong way
            "gst_stop": [5.0, None, None],
            "gst_sign": [1, 0, 0],
            "msprt_stop": [None, None, None],
            "msprt_sign": [0, 0, 0],
        }
    )
    summary = replay_summary(replay).set_index("method")
    assert summary.loc["naive", "declared"] == 3
    assert summary.loc["naive", "not_confirmed_at_end"] == 2
    assert summary.loc["gst", "not_confirmed_at_end"] == 0
    assert summary.loc["msprt", "declared"] == 0
    assert summary.loc["fixed", "declared"] == 2


def test_looks_without_new_users_are_dropped():
    cp = simulate_checkpoints(n_looks=5, seed=0)
    cp = pd.concat([cp, cp.iloc[[2]]]).sort_values("time", kind="stable").reset_index(drop=True)
    assert len(series_crossings(cp)["times"]) == 5


def test_checkpoint_data_rejects_missing_columns():
    with pytest.raises(ValueError):
        CheckpointData(name="x", df=pd.DataFrame({"series": [1]}), id_cols=["series"])
