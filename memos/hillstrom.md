# Experiment readout: Hillstrom

**Question.** Should we send customers the men's or the women's merchandise e-mail, instead of no e-mail, to drive site visits in the following two weeks?

**Decision rule, fixed before reading results.** Primary metric `visit`, two-sided alpha 0.05, minimum worthwhile lift +5.0%.
Guardrails: `spend` must not drop by more than 10%.

## Decision

### Mens E-Mail vs No E-Mail: **SHIP**

- Primary metric improved: lift +72.1% (97.5% CI +62.6% to +81.6%, p=5.48e-113).
- Lift is at or above the minimum practical effect of +5.0%.
- No sample ratio mismatch (p=0.904).
- All guardrails passed: spend.

### Womens E-Mail vs No E-Mail: **SHIP**

- Primary metric improved: lift +42.6% (97.5% CI +34.4% to +50.8%, p=1.93e-44).
- Lift is at or above the minimum practical effect of +5.0%.
- No sample ratio mismatch (p=0.904).
- All guardrails passed: spend.

## Evidence

### 1. Sample ratio check
Passed: chi-square 0.20 on 2 df, p = 0.904 (flagged below 0.001).

| Arm | Observed | Expected |
|---|---:|---:|
| No E-Mail | 21,306 | 21,333 |
| Mens E-Mail | 21,307 | 21,333 |
| Womens E-Mail | 21,387 | 21,333 |

### 2. Primary metric: `visit`
2 treatment arms are compared with control. p-values are Holm-adjusted; confidence intervals use the Bonferroni width (alpha / 2), because Holm has no matching interval.

| Arm | Control | Treatment | Lift | CI on lift | p |
|---|---:|---:|---:|---:|---:|
| Mens E-Mail | 0.1062 | 0.1828 | +72.1% | 97.5%: +62.6% to +81.6% | <0.001 |
| Womens E-Mail | 0.1062 | 0.1514 | +42.6% | 97.5%: +34.4% to +50.8% | <0.001 |

### 3. Variance reduction (CUPED)
Same comparison, adjusted for pre-experiment covariates. The decision above uses the unadjusted estimate; this is a sharper view of the same effect.

| Arm | Covariates | Adjusted lift | CI on lift | Variance removed |
|---|---|---:|---:|---:|
| Mens E-Mail | history, recency | +72.2% | +62.7% to +81.6% | 0.89% |
| Womens E-Mail | history, recency | +42.6% | +34.4% to +50.8% | 0.74% |

### 4. Guardrails
One-sided non-inferiority tests: a guardrail passes only if the data rule out a drop larger than its margin.

| Arm | Metric | Change | Worst plausible change | Margin | Status |
|---|---|---:|---:|---:|---|
| Mens E-Mail | spend | +117.9% | +64.6% | -10% | pass |
| Womens E-Mail | spend | +65.0% | +23.0% | -10% | pass |

### 5. Segments (exploratory)
> **Exploratory.** 30 segment levels were analysed, with Benjamini-Hochberg correction (FDR 0.05). Segment results suggest follow-up tests; they never change the decision.

Does the effect differ across segments? Cochran's Q test per dimension on the absolute difference, BH-adjusted across dimensions. Relative lifts can look very different between segments with different baseline rates even when the absolute effect is the same.

| Arm | Dimension | Levels | Q | q (BH) | Effect varies? |
|---|---|---:|---:|---:|---|
| Mens E-Mail | channel | 3 | 0.4 | 0.799 | no evidence |
| Mens E-Mail | zip_code | 3 | 0.7 | 0.799 | no evidence |
| Mens E-Mail | newbie | 2 | 0.1 | 0.799 | no evidence |
| Mens E-Mail | history_segment | 7 | 9.5 | 0.584 | no evidence |
| Womens E-Mail | channel | 3 | 0.1 | 0.970 | no evidence |
| Womens E-Mail | zip_code | 3 | 3.6 | 0.326 | no evidence |
| Womens E-Mail | newbie | 2 | 2.5 | 0.326 | no evidence |
| Womens E-Mail | history_segment | 7 | 5.1 | 0.707 | no evidence |

No dimension shows evidence that the effect differs across its levels.

## Limitations

- This is a fixed-horizon test: its p-values are valid only when read once, at the planned end. Checking repeatedly and stopping on a good day inflates false positives.
- Lift intervals use the delta method (a normal approximation), which is accurate at these sample sizes but can be poor below about 1,000 units per arm.
- Outcomes cover only the two weeks after the e-mail; unsubscribes and e-mail fatigue were not measured.
- Data are from 2008 (MineThatData challenge); treat the effect sizes as illustrative, not as current benchmarks.
