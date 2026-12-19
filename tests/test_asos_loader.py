"""ASOS loader: checks against the real file (skipped if not downloaded)."""

import pytest

from readout.loaders.asos import DEFAULT_PATH, load_asos

pytestmark = pytest.mark.skipif(not DEFAULT_PATH.exists(), reason="ASOS data not downloaded")


def test_counts_match_the_datasheet():
    data, dropped = load_asos()
    n_series = len(list(data.series())) + len(dropped)
    assert n_series == 396  # 99 treatments x 4 metrics
    assert data.df["experiment_id"].nunique() <= 78


def test_unusable_series_are_reported_with_a_reason():
    data, dropped = load_asos()
    assert dropped and all(d.reason for d in dropped)
    assert data.df[["var_c", "var_t"]].notna().all().all()
