# BI

`uv run python scripts/export_for_bi.py` writes one tidy CSV per table to `exports/`. Every file has a `dataset` column, so one dashboard can cover every dataset.

| File | One row per | Use it for |
|---|---|---|
| `decisions.csv` | dataset × arm | Verdict cards and reasons |
| `effects.csv` | dataset × arm × kind (`raw` / `cuped`) | Lift with CI error bars; variance removed |
| `guardrails.csv` | dataset × arm × metric | Pass/fail table against margins |
| `srm.csv` | dataset × arm | Observed vs expected sample sizes |
| `segments.csv` | dataset × arm × segment level | Exploratory per-segment lifts (BH q-values) |
| `heterogeneity.csv` | dataset × arm × dimension | Whether the effect varies by dimension |
| `sensitivity.csv` | dataset � arm � prior success rate | Detectable lift (MDE) and false-positive risk |
| `asos_replay.csv` | ASOS series � confirmation setting | When naive peeking, GST and mSPRT would have stopped |
| `asos_replay_summary.csv` | method � confirmation setting | Calls made, calls not supported at the end, median stop |
| `not_applicable.csv` | dataset × feature | Features a dataset cannot support, and why |

Every statistic is already computed. Don't build p-values, CIs or lifts as calculated fields: chart the columns as they are.

- Tableau Public: TBD
