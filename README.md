# Experiment Readout Studio

Turns raw A/B test data into the readout a product team actually acts on: a set of trust checks, the effect with honest uncertainty, and a one-page **ship / don't ship / inconclusive** memo with the reasons written out.

> **Example: Hillstrom e-mail campaign (64,000 customers, 3 arms).**
> *Should we send the men's or the women's merchandise e-mail instead of no e-mail?*
> Both ship. Men's e-mail: site visits **+72.1%** (97.5% CI +62.6% to +81.6%). Women's: **+42.6%** (+34.4% to +50.8%). No sample ratio mismatch, and the spend guardrail passes. No segment shows a reliably different effect.
> Full memo: [`memos/hillstrom.md`](memos/hillstrom.md)

## What a readout contains

Every readout runs the same steps in the same order, the way experimentation platforms such as Microsoft ExP, Spotify Confidence and Eppo do:

1. **Sample ratio mismatch (SRM) gate.** A chi-square test of observed arm sizes against the *intended* split. If assignment is broken, the decision is `INVALID` and nothing else is read.
2. **Primary metric.** Difference in means with unpooled standard errors, plus relative lift with a delta-method confidence interval. With several treatment arms, p-values are Holm-adjusted and intervals use Bonferroni width.
3. **Variance reduction (CUPED).** Pre-experiment covariates remove noise without biasing the effect. The amount of variance removed is reported, even when it is small.
4. **Guardrails.** One-sided non-inferiority tests: a metric passes only if the data rule out a drop larger than a margin fixed in advance. "Harm detected" is reported separately from "harm not ruled out (too little data)".
5. **Segments, exploratory.** Per-segment effects with Benjamini-Hochberg correction, plus a Cochran's Q test of whether the effect really *differs* across segments. A significant segment next to a non-significant one is not evidence that they differ. Segments never drive the decision.
6. **Decision.** Rule-based, with written reasons:
   - SRM fails → `INVALID`
   - any guardrail fails → `DON'T SHIP`
   - significant win at or above the minimum worthwhile lift → `SHIP`
   - significant win below it → `INCONCLUSIVE` (real but too small)
   - significant loss → `DON'T SHIP`
   - otherwise → `INCONCLUSIVE`, with the range of effects the data still allow

   This mirrors the decision framework Spotify published: superiority on success metrics, non-inferiority on guardrails ([Schultzberg et al., 2024](https://arxiv.org/abs/2402.11609)).

The business question, primary metric, guardrail margins and minimum worthwhile lift live in [`readout/config.py`](readout/config.py) and are fixed before results are read: a light form of pre-registration.

## How the statistics are validated

The methods are tested on simulated experiments where the true effect is known, not only on "it runs":

- **A/A tests:** over 1,000 simulated runs with no effect, the false-positive rate stays within 3–7% (target 5%), with and without CUPED, and with unequal splits.
- **CUPED:** unbiased, and the variance it removes matches the theoretical rho² within 0.03.
- **SRM:** an injected 52/48 split is caught in every run. False alarms stay near the 1-in-1,000 design rate.
- **Ratio metrics:** the delta method keeps 5% false positives. The naive "treat every session as independent" test does not.
- **Guardrails, Holm, BH and Cochran's Q:** each meets its stated error rate in simulation.

```bash
uv run pytest
```

## Run it

```bash
uv sync --extra app
uv run python scripts/download_data.py      # fetches the Hillstrom data (~4 MB)
uv run streamlit run app/streamlit_app.py   # interactive readout + memo
uv run python scripts/export_for_bi.py      # tidy CSVs for Tableau / Power BI + memos
```

## Layout

| Path | What it holds |
|---|---|
| `readout/` | All statistics. Nothing outside this package computes a p-value, CI or lift. |
| `readout/pipeline.py` | `run_readout(data, spec)`: the single entry point |
| `readout/loaders/` | One loader per dataset, each returning a common `ExperimentData` format |
| `sim/` | Simulated experiments with known effects, used by the calibration tests |
| `app/` | Streamlit UI; it only displays what the pipeline returns |
| `memos/` | Generated example memos |
| `exports/` | CSVs for BI tools (generated, not committed) |

## Datasets

| Dataset | Status | What it shows |
|---|---|---|
| [Hillstrom e-mail challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) (2008) | ✅ | Three arms, Holm correction, CUPED, guardrails, segments |
| ASOS Digital Experiments (NeurIPS 2021) | Planned | Sequential testing: why checking results every day inflates false positives |
| Upworthy Research Archive (2021) | Planned | Many headline tests: winner's curse and empirical-Bayes shrinkage |
| Criteo Uplift (2021) | Planned | Model-based variance reduction (CUPAC) on 12 anonymised features |

## Limitations

- Every test here is fixed-horizon: its p-values are valid only when read once, at the planned end.
- Lift intervals use a normal approximation (the delta method), which needs reasonably large samples.
- User-level randomisation assumes users don't affect each other. That breaks in two-sided marketplaces such as food delivery, where switchback designs are used instead.
- Hillstrom outcomes cover two weeks, so long-term effects such as e-mail fatigue are not measured.

## References

- Deng, Xu, Kohavi, Walker (2013). *Improving the sensitivity of online controlled experiments by utilizing pre-experiment data* (CUPED).
- Kohavi, Tang, Xu (2020). *Trustworthy Online Controlled Experiments*. Cambridge University Press.
- Kohavi, Deng, Vermeer (2022). *A/B Testing Intuition Busters*. KDD.
- Fabijan et al. (2019). *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments*. KDD.
- Schultzberg, Ankargren, Frånberg (2024). *Risk-aware product decisions in A/B tests with multiple metrics*. arXiv:2402.11609.
- Benjamini, Hochberg (1995). *Controlling the false discovery rate*. JRSS B.

## Author

Built by Siddhant (BMS College of Engineering, Bengaluru). AI coding tools were used for minor help.
