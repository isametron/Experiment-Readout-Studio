"""Tables only reshape the readout: values must match it exactly."""

import pytest

from readout.pipeline import ReadoutSpec, run_readout
from readout.tables import readout_tables
from sim.simulate import simulate_experiment, simulate_segmented_experiment

SPEC = ReadoutSpec(
    primary_metric="y",
    min_practical_lift=0.02,
    guardrails={"y": {"margin": 0.02, "margin_type": "relative"}},
)


def test_tables_copy_values_from_the_readout():
    readout = run_readout(simulate_experiment(n=10_000, true_effect=0.5, seed=0), SPEC)
    tables = readout_tables(readout)
    effects = tables["effects"].set_index("kind")
    assert effects.loc["raw", "rel_lift"] == pytest.approx(readout.primary["treatment"].rel_lift)
    assert effects.loc["cuped", "variance_reduction"] == pytest.approx(
        readout.cuped["treatment"].variance_reduction
    )
    assert tables["decisions"].loc[0, "decision"] == readout.decisions["treatment"].label
    assert tables["guardrails"].loc[0, "status"] == readout.guardrails["treatment"][0].status
    assert set(tables["srm"]["arm"]) == {"control", "treatment"}


def test_every_table_has_a_dataset_column():
    readout = run_readout(simulate_experiment(n=5000, seed=1), SPEC)
    for df in readout_tables(readout).values():
        assert df.columns[0] == "dataset"


def test_not_applicable_features_are_listed_not_dropped():
    readout = run_readout(simulate_experiment(n=5000, seed=2), SPEC)
    na = readout_tables(readout)["not_applicable"]
    assert list(na["feature"]) == ["segments"]
    assert readout_tables(readout)["segments"].empty


def test_segment_tables_have_one_row_per_level_and_dimension():
    effects = dict.fromkeys("abc", 0.1)
    exp = simulate_segmented_experiment(n=6000, effect_by_level=effects, seed=3)
    tables = readout_tables(run_readout(exp, SPEC))
    assert sorted(tables["segments"]["level"]) == ["a", "b", "c"]
    assert list(tables["heterogeneity"]["dimension"]) == ["segment"]
