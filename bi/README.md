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
| `not_applicable.csv` | dataset × feature | Features a dataset cannot support, and why |

Every statistic is already computed. Don't build p-values, CIs or lifts as calculated fields: chart the columns as they are.

- Tableau Public: TBD
