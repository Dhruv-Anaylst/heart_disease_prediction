"""Interactive aggregate evaluation. No patient inputs or classifications."""

from pathlib import Path
import pandas as pd
import streamlit as st


def table(frame, hide_index=False):
    markup = frame.to_html(
        escape=True,
        index=not hide_index,
        border=0,
        na_rep="—",
        float_format=lambda x: f"{x:,.4f}",
    )
    st.html(
        '<div style="overflow:auto;max-height:380px;font-size:.9rem">'
        + markup
        + "</div>"
    )


OUT = Path(__file__).resolve().parent / "reports"
st.set_page_config(page_title="Heart dataset | Model validation", layout="wide")
st.caption("HEART DATASET   /   MODEL VALIDATION")
st.title("A closer look at classification errors")
st.write(
    "Explore archive labels only. The meaning of the target has not been independently verified. This is a classroom exercise. Never use these results for diagnosis or care."
)
seed = st.sidebar.selectbox("Partition seed", list(range(20, 30)))
cutoff = st.sidebar.select_slider(
    "Score cutoff", options=[n / 10 for n in range(1, 10)], value=0.5
)
frame = pd.read_csv(OUT / "thresholds.csv")
row = frame[(frame.seed == seed) & (frame.cutoff == cutoff)].iloc[0]
a, b, c = st.columns(3)
a.metric("Label 1 recall", f"{row.recall_1:.1%}")
b.metric("Label 0 recall", f"{row.recall_0:.1%}")
c.metric("Mismatches", f"{row.fp + row.fn:.0f}")
table(
    pd.DataFrame(
        [[int(row.tn), int(row.fp)], [int(row.fn), int(row.tp)]],
        index=["Observed 0", "Observed 1"],
        columns=["Predicted 0", "Predicted 1"],
    )
)
st.image(str(OUT / "study.png"), use_container_width=True)
st.caption(
    "The figure summarizes all seeds. The sidebar controls the matrix and tables."
)
for title, name in [
    ("Out-of-fold comparison", "repeats"),
    ("Logistic score bins", "reliability"),
]:
    st.subheader(title)
    data = pd.read_csv(OUT / f"{name}.csv")
    table(data[data.seed == seed].round(4), hide_index=True)
