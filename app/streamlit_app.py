"""Streamlit UI. Calls readout.pipeline only; no statistics here.

Run with: uv run streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from readout import power  # noqa: E402
from readout.config import ALPHA, PRIOR_SUCCESS_RATES  # noqa: E402
from readout.loaders import LOADERS, available_datasets  # noqa: E402
from readout.loaders.asos import DEFAULT_PATH as ASOS_PATH  # noqa: E402
from readout.loaders.asos import load_asos  # noqa: E402
from readout.memo import render_memo, render_replay_memo  # noqa: E402
from readout.pipeline import run_readout  # noqa: E402
from readout.sequential import run_replay, series_crossings  # noqa: E402
from readout.tables import readout_tables  # noqa: E402

PLAN = "Plan a test"
REPLAY = "Peeking replay (ASOS)"

VERDICT_STYLE = {
    "SHIP": st.success,
    "DON'T SHIP": st.error,
    "INCONCLUSIVE": st.warning,
    "INVALID": st.error,
}

CODE_SNIPPET = """from readout.loaders import LOADERS
from readout.pipeline import run_readout
from readout.memo import render_memo

readout = run_readout(LOADERS["{name}"].load())
print(render_memo(readout))"""


@st.cache_resource(show_spinner="Running the readout...")
def get_readout(name: str):
    return run_readout(LOADERS[name].load())


def lift_chart(effects):
    """Point estimate and CI per arm, raw vs CUPED. Values come from the readout."""
    base = alt.Chart(effects).encode(
        y=alt.Y("arm:N", title=None),
        color=alt.Color("kind:N", title="Estimate"),
        yOffset="kind:N",
    )
    bars = base.mark_rule(strokeWidth=3).encode(
        x=alt.X("rel_ci_low:Q", title="Relative lift", axis=alt.Axis(format="%")),
        x2="rel_ci_high:Q",
    )
    points = base.mark_point(filled=True, size=80).encode(
        x="rel_lift:Q",
        tooltip=["arm", "kind", alt.Tooltip("rel_lift:Q", format="+.1%")],
    )
    zero = alt.Chart().mark_rule(strokeDash=[4, 4]).encode(x=alt.datum(0))
    return (bars + points + zero).properties(height=60 * len(effects))


def show_verdicts(readout) -> None:
    cols = st.columns(len(readout.decisions))
    for col, (arm, decision) in zip(cols, readout.decisions.items(), strict=True):
        with col:
            VERDICT_STYLE[decision.label](
                f"**{arm}** vs {readout.control_arm}: **{decision.label}**"
            )
            for reason in decision.reasons:
                st.markdown(f"- {reason}")


def show_tabs(name: str, readout, tables) -> None:
    memo = render_memo(readout)
    tabs = st.tabs(
        ["Memo", "Primary metric", "Sensitivity", "Guardrails", "Segments", "Sample ratio", "Code"]
    )
    with tabs[0]:
        st.download_button("Download memo (.md)", memo, file_name=f"{name}_memo.md")
        st.markdown(memo)
    with tabs[1]:
        st.altair_chart(lift_chart(tables["effects"]), use_container_width=True)
        st.dataframe(tables["effects"], hide_index=True)
    with tabs[2]:
        st.caption(
            "Smallest true lift the test would catch with 80% power, and the chance a "
            "significant win is false given how often tested ideas work."
        )
        st.dataframe(tables["sensitivity"], hide_index=True)
    with tabs[3]:
        st.dataframe(tables["guardrails"], hide_index=True)
    with tabs[4]:
        st.caption("Exploratory. Benjamini-Hochberg corrected; never drives the decision.")
        st.dataframe(tables["heterogeneity"], hide_index=True)
        st.dataframe(tables["segments"], hide_index=True)
    with tabs[5]:
        st.dataframe(tables["srm"], hide_index=True)
    with tabs[6]:
        st.markdown("Everything on this page comes from one call to the `readout` package:")
        st.code(CODE_SNIPPET.format(name=name), language="python")
    if not tables["not_applicable"].empty:
        st.info("Not applicable for this dataset:")
        st.dataframe(tables["not_applicable"], hide_index=True)


def show_planner() -> None:
    """Sample size and MDE planner. Every number comes from readout.power."""
    st.subheader("How many users does a test need?")
    left, right = st.columns(2)
    with left:
        baseline = st.number_input("Baseline mean (e.g. conversion rate)", 0.0001, value=0.10)
        sd = st.number_input(
            "Per-user standard deviation (for a rate p: sqrt(p(1-p)))",
            0.0001,
            value=0.30,
        )
        lift = st.number_input("Lift to detect (relative)", 0.001, value=0.05, format="%.3f")
    with right:
        share = st.slider(
            "Treatment share of each treatment-vs-control comparison", 0.05, 0.95, 0.5
        )
        arms = st.number_input("Treatment arms (Bonferroni alpha / arms)", 1, 10, value=1)
        reduction = st.slider("Variance removed by CUPED", 0.0, 0.9, 0.0)
    n = power.sample_size(
        mde=lift * baseline,
        variance=sd**2,
        treatment_share=share,
        variance_reduction=reduction,
        n_comparisons=int(arms),
    )
    st.metric("Users needed per comparison (treatment + control)", f"{n:,}")
    st.caption(f"Two-sided alpha {ALPHA}, 80% power.")
    risks = {
        f"{prior:.0%} of ideas work": f"{power.false_positive_risk(prior):.0%}"
        for prior in PRIOR_SUCCESS_RATES
    }
    st.markdown("**Share of significant wins that are false** (Kohavi, Deng & Vermeer, 2022)")
    st.table(pd.Series(risks, name="false-positive risk"))


@st.cache_resource(show_spinner="Replaying every ASOS series (about a minute, once)...")
def get_replay():
    data, dropped = load_asos()
    return data, run_replay(data, dropped)


def boundary_chart(c: dict) -> alt.LayerChart:
    """z over time against the naive and GST boundaries (values from readout)."""
    df = pd.DataFrame({"day": c["times"], "z": c["z"], "GST": c["gst_bounds"]})
    df["naive"] = c["naive_bound"]
    lines = df.melt("day", ["GST", "naive"], var_name="boundary", value_name="bound")
    both_sides = pd.concat([lines.assign(side="+"), lines.assign(side="-", bound=-lines["bound"])])
    bounds = (
        alt.Chart(both_sides)
        .mark_line(strokeDash=[4, 4])
        .encode(
            x="day:Q",
            y="bound:Q",
            color=alt.Color(
                "boundary:N",
                title="Boundary",
                scale=alt.Scale(domain=["GST", "naive"], range=["#e45756", "#4c78a8"]),
            ),
            detail="side:N",
        )
    )
    z = (
        alt.Chart(df)
        .mark_line(point=alt.OverlayMarkDef(color="gray"), color="gray")
        .encode(
            x=alt.X("day:Q", title="Days since start"),
            y=alt.Y("z:Q", title="z-score", scale=alt.Scale(domain=[-8, 8], clamp=True)),
            tooltip=["day", alt.Tooltip("z:Q", format=".2f")],
        )
    )
    return (bounds + z).properties(height=320)


def show_replay() -> None:
    if not ASOS_PATH.exists():
        st.error("ASOS data not found. Run `uv run python scripts/download_data.py` first.")
        return
    data, report = get_replay()
    st.dataframe(report.summary, hide_index=True)
    st.subheader("One series, look by look")
    st.caption("Dashed: GST (O'Brien-Fleming) and naive fixed-horizon boundaries.")
    keys = [key for key, _ in data.series()]
    key = st.selectbox(
        "Experiment / variant / metric", keys, format_func=lambda k: " / ".join(map(str, k))
    )
    rows = dict(data.series())[key]
    st.altair_chart(boundary_chart(series_crossings(rows)), use_container_width=True)
    with st.expander("Full memo"):
        st.markdown(render_replay_memo(report))


def main() -> None:
    st.set_page_config(page_title="Experiment Readout Studio", layout="wide")
    st.title("Experiment Readout Studio")
    names = available_datasets()
    pages = [*names, REPLAY, PLAN]
    page = st.sidebar.selectbox("View", pages, format_func=lambda p: p.title() if p in names else p)
    if page == PLAN:
        show_planner()
        return
    if page == REPLAY:
        show_replay()
        return

    readout = get_readout(page)
    tables = readout_tables(readout)
    st.caption(readout.spec.question)
    show_verdicts(readout)
    show_tabs(page, readout, tables)


main()
