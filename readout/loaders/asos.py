"""Loader for the ASOS Digital Experiments Dataset (Liu et al., NeurIPS 2021).

Source: https://osf.io/64jsb (CC BY 4.0). 24,153 rows from 78 experiments
run in 2019-2020: cumulative control/treatment counts, means and variances
for four anonymised metrics, read every day or half day.

Verified 2026-12-18: columns experiment_id, variant_id, metric_id,
time_since_start (days), count_c, count_t, mean_c, mean_t, variance_c,
variance_t. 99 treatments, 396 series (treatment x metric).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from readout.schema import CheckpointData, NotApplicable

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "asos.csv"
ID_COLS = ["experiment_id", "variant_id", "metric_id"]
RENAME = {"time_since_start": "time", "variance_c": "var_c", "variance_t": "var_t"}


def load_asos(path: Path = DEFAULT_PATH) -> tuple[CheckpointData, list[NotApplicable]]:
    """Load the checkpoints, dropping series that cannot be tested.

    Returns the usable series and one NotApplicable per dropped series, so
    nothing is skipped silently. Two reasons occur in the data:
    - variances missing on metrics 2-4 (a capture issue the datasheet notes;
      34 series in the file);
    - cumulative counts that go down at some look, so the looks are not
      nested samples and the sequential maths does not apply.
    """
    df = pd.read_csv(path, dtype={"experiment_id": str}).rename(columns=RENAME)
    kept, dropped = [], []
    for key, rows in df.groupby(ID_COLS, sort=True):
        reason = _unusable_reason(rows.sort_values("time"))
        if reason:
            dropped.append(NotApplicable(feature=f"series {_label(key)}", reason=reason))
        else:
            kept.append(rows)
    data = CheckpointData(name="asos", df=pd.concat(kept, ignore_index=True), id_cols=ID_COLS)
    return data, dropped


def _unusable_reason(rows: pd.DataFrame) -> str | None:
    if rows[["var_c", "var_t"]].isna().any().any():
        return "variance not recorded (data capture issue noted in the ASOS datasheet)"
    if np.any(np.diff(rows["count_c"]) < 0) or np.any(np.diff(rows["count_t"]) < 0):
        return "cumulative user counts decrease between looks"
    return None


def _label(key: tuple) -> str:
    experiment, variant, metric = key
    return f"{experiment} / variant {variant} / metric {metric}"
