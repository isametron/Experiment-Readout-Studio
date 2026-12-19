"""Statistical constants and per-dataset settings. No statistics here."""

ALPHA = 0.05  # two-sided, primary metrics
SRM_THRESHOLD = 0.001  # SRM is flagged when p < this
GUARDRAIL_ALPHA = 0.05  # one-sided, non-inferiority
MIN_SEGMENT_UNITS = 100  # segment levels smaller than this per arm are not tested

# The business question each readout answers, stated before looking at results.
QUESTION = {
    "hillstrom": (
        "Should we send customers the men's or the women's merchandise e-mail, "
        "instead of no e-mail, to drive site visits in the following two weeks?"
    ),
}

# Dataset-specific caveats printed in the memo's limitations section.
DATASET_NOTES = {
    "hillstrom": [
        "Outcomes cover only the two weeks after the e-mail; unsubscribes and e-mail "
        "fatigue were not measured.",
        "Data are from 2008 (MineThatData challenge); treat the effect sizes as "
        "illustrative, not as current benchmarks.",
    ],
}

# Primary (decision) metric per dataset. Assumed "higher is better".
PRIMARY_METRIC = {
    "hillstrom": "visit",
}

# Guardrail margins per dataset and metric.
# margin_type "relative": margin is a fraction of the control mean (0.10 = 10%).
# margin_type "absolute": margin is in the metric's own units.
GUARDRAILS = {
    "hillstrom": {
        "spend": {"margin": 0.10, "margin_type": "relative", "higher_is_better": True},
    },
}

# Smallest relative lift on the primary metric worth shipping for.
MIN_PRACTICAL_LIFT = {
    "hillstrom": 0.05,
}

# Share of tested ideas that truly work, for the false-positive-risk line in
# the memo. Published rates range from about 8% (Airbnb search) to 33%
# (Microsoft); Kohavi, Deng & Vermeer (2022).
PRIOR_SUCCESS_RATES = (0.10, 0.33)
