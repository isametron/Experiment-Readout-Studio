"""Streamlit UI. Calls readout.pipeline only; no statistics here.

Run with: uv run streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import altair as alt
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from readout.loaders import LOADERS, available_datasets  # noqa: E402
from readout.memo import render_memo  # noqa: E402
from readout.pipeline import run_readout  # noqa: E402
from readout.tables import readout_tables  # noqa: E402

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
    tabs = st.tabs(["Memo", "Primary metric", "Guardrails", "Segments", "Sample ratio", "Code"])
    with tabs[0]:
        st.download_button("Download memo (.md)", memo, file_name=f"{name}_memo.md")
        st.markdown(memo)
    with tabs[1]:
        st.altair_chart(lift_chart(tables["effects"]), use_container_width=True)
        st.dataframe(tables["effects"], hide_index=True)
    with tabs[2]:
        st.dataframe(tables["guardrails"], hide_index=True)
    with tabs[3]:
        st.caption("Exploratory. Benjamini-Hochberg corrected; never drives the decision.")
        st.dataframe(tables["heterogeneity"], hide_index=True)
        st.dataframe(tables["segments"], hide_index=True)
    with tabs[4]:
        st.dataframe(tables["srm"], hide_index=True)
    with tabs[5]:
        st.markdown("Everything on this page comes from one call to the `readout` package:")
        st.code(CODE_SNIPPET.format(name=name), language="python")
    if not tables["not_applicable"].empty:
        st.info("Not applicable for this dataset:")
        st.dataframe(tables["not_applicable"], hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Experiment Readout Studio", layout="wide")
    st.title("Experiment Readout Studio")
    names = available_datasets()
    if not names:
        st.error("No datasets found. Run `uv run python scripts/download_data.py` first.")
        return

    name = st.sidebar.selectbox("Dataset", names, format_func=str.title)
    readout = get_readout(name)
    tables = readout_tables(readout)

    st.caption(readout.spec.question)
    show_verdicts(readout)
    show_tabs(name, readout, tables)


main()
