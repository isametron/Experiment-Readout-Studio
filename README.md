# Experiment Readout Studio

Turns raw A/B test data into the readout a product team actually acts on: a set of trust checks, the effect with honest uncertainty, and a one-page **ship / don't ship / inconclusive** memo with the reasons written out.

> **Example: Hillstrom e-mail campaign (64,000 customers, 3 arms).**
> *Should we send the men's or the women's merchandise e-mail instead of no e-mail?*
> Both ship. Men's e-mail: site visits **+72.1%** (97.5% CI +62.6% to +81.6%). Women's: **+42.6%** (+34.4% to +50.8%). No sample ratio mismatch, and the spend guardrail passes. No segment shows a reliably different effect.
> Full memo: [`memos/hillstrom.md`](memos/hillstrom.md)

> **Example: what checking results every day costs (ASOS, 354 metric series from 76 real experiments).**
> Stopping at the first p < 0.05 makes 206 calls; reading once at the end makes 93, and 116 of the 206 early calls are not supported by the full-length read. A group sequential test (O'Brien-Fleming) still stops at a median of half-way through the run, with error control. Several "significant" days turn out to be single-checkpoint data glitches, so the replay also waits one extra look before acting.
> Full memo: [`memos/asos.md`](memos/asos.md)

## What a readout contains

Every readout runs the same steps in the same order, the way experimentation platforms such as Microsoft ExP, Spotify Confidence and Eppo do:

1. **Sample ratio mismatch (SRM) gate.** A chi-square test of observed arm sizes against the *intended* split. If assignment is broken, the decision is `INVALID` and nothing else is read.
2. **Primary metric.** Difference in means with unpooled standard errors, plus relative lift with a delta-method confidence interval. With several treatment arms, p-values are Holm-adjusted and intervals use Bonferroni width.
3. **Variance reduction (CUPED).** Pre-experiment covariates remove noise without biasing the effect. The amount of variance removed is reported, even when it is small.
4. **Guardrails.** One-sided non-inferiority tests: a metric passes only if the data rule out a drop larger than a margin fixed in advance. "Harm detected" is reported separately from "harm not ruled out (too little data)".
5. **Segments, exploratory.** Per-segment effects with Benjamini-Hochberg correction, plus a Cochran's Q test of whether the effect really *differs* across segments. A significant segment next to a non-significant one is not evidence that they differ. Segments never drive the decision.
6. **How much to trust a win.** The smallest lift the test could reliably detect (MDE at 80% power), and the false-positive risk of a significant result for a given share of ideas that really work (Kohavi, Deng & Vermeer, 2022). A sample-size planner in the app uses the same functions.
7. **Decision.** Rule-based, with written reasons:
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
- **Power:** a test sized by the planner detects an effect of exactly its MDE in 76–84% of runs (target 80%). The false-positive-risk formula matches both a simulation and Kohavi et al.'s published figures.
- **Sequential testing, 20 looks per experiment:** naive peeking gives about 23% false positives; the group sequential test 5%; mSPRT under 1%. GST keeps nearly all of the single-look test's power (78% vs 81%); mSPRT has much less (47%). GST boundaries match the published Lan-DeMets O'Brien-Fleming table (4.877, 3.357, 2.680, 2.290, 2.031) to three decimals.

```bash
uv run pytest
```

## Run it

```bash
uv sync --extra app
uv run python scripts/download_data.py      # fetches Hillstrom (~4 MB) and ASOS (~3 MB)
uv run streamlit run app/streamlit_app.py   # readouts, peeking replay, sample-size planner
uv run python scripts/export_for_bi.py      # tidy CSVs for Tableau / Power BI + memos (about 2 min)
```

## Layout

| Path | What it holds |
|---|---|
| `readout/` | All statistics. Nothing outside this package computes a p-value, CI or lift. |
| `readout/pipeline.py` | `run_readout(data, spec)`: the single entry point |
| `readout/sequential.py` | Group sequential boundaries, mSPRT / always-valid p-values, and the peeking replay |
| `readout/power.py` | MDE, sample size and false-positive risk |
| `readout/loaders/` | One loader per dataset. User-level data becomes `ExperimentData`; checkpoint data (ASOS) becomes `CheckpointData` |
| `sim/` | Simulated experiments with known effects, used by the calibration tests |
| `app/` | Streamlit UI; it only displays what the pipeline returns |
| `memos/` | Generated example memos |
| `exports/` | CSVs for BI tools (generated, not committed) |

## Datasets

| Dataset | Status | What it shows |
|---|---|---|
| [Hillstrom e-mail challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) (2008) | ✅ | Three arms, Holm correction, CUPED, guardrails, segments |
| [ASOS Digital Experiments](https://osf.io/64jsb) (NeurIPS 2021) | ✅ | Sequential testing: peeking vs group sequential vs mSPRT, replayed on 76 of its 78 real experiments |
| Upworthy Research Archive (2021) | Planned | Many headline tests: winner's curse and empirical-Bayes shrinkage |
| Criteo Uplift (2021) | Planned | Model-based variance reduction (CUPAC) on 12 anonymised features |

## Limitations

- The per-experiment readouts are fixed-horizon: their p-values are valid only when read once, at the planned end. The ASOS replay shows what happens otherwise and which sequential method to use instead.
- The ASOS replay has no ground truth: a call the full-length read does not support may be a false alarm or a real effect that faded (novelty).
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
- Lan, DeMets (1983). *Discrete sequential boundaries for clinical trials*. Biometrika.
- Jennison, Turnbull (2000). *Group Sequential Methods with Applications to Clinical Trials*. Chapman & Hall.
- Johari, Koomen, Pekelis, Walsh (2022). *Always valid inference: continuous monitoring of A/B tests*. Operations Research.
- Liu, Cardoso, Couturier, McCoy (2021). *Datasets for online controlled experiments*. NeurIPS Datasets and Benchmarks.

## Author

Built by Siddhant (BMS College of Engineering, Bengaluru). AI coding tools were used for minor help.
