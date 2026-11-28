"""Page 00: home page of the demo (UI polish, Marcin).

Project overview, headline findings with their sources, one overview chart and the suggested demo route.
Reads only results/summary/cog.parquet (optional); never loads models.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from tabs.ui import DEMO_ROUTE, FINDINGS, GLOSSARY, MODEL_LABELS, SUMMARY_PATH, cog_overview, plot_cog_overview

st.title("Inside a Language Model")
st.markdown(
    "#### Probing and the logit lens: where do frozen Transformers store grammar, and when do they decide "
    "what to say next?"
)
st.caption("HLT 2026 · Group 11 · University of Pisa")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Frozen models", len(MODEL_LABELS), help=", ".join(MODEL_LABELS.values()))
col2.metric("Languages", 2, help="English and Italian (Universal Dependencies EWT, ISDT and parallel PUD)")
col3.metric("Probe types", 2, help="Linear (logistic regression) and a one-hidden-layer MLP")
col4.metric("Lenses", 3, help="Logit lens, tuned lens and Jacobian lens")

st.markdown(
    "We never train the language models. We freeze them and look inside, layer by layer, in two ways: "
    "**probing** asks *can a small classifier read the part of speech (UPOS) of each word from this layer?*, "
    "and the **lens** asks *what would the model say next if it stopped at this layer?*"
)

st.subheader("Main findings")
for start in range(0, len(FINDINGS), 3):
    columns = st.columns(3)
    for column, finding in zip(columns, FINDINGS[start: start + 3]):
        with column.container(border=True):
            st.markdown(f"**{finding['title']}**")
            st.markdown(finding["text"])
            st.caption(f"Page: {finding['page']} · Source: `{finding['source']}`")

st.subheader("Where does grammar sit in each model?")
overview = pd.DataFrame()
if SUMMARY_PATH.is_file():
    try:
        overview = cog_overview(pd.read_parquet(SUMMARY_PATH))
    except (OSError, ValueError) as err:
        st.warning(f"Could not read {SUMMARY_PATH.name}: {err}")
if overview.empty:
    st.info(
        "The overview needs `results/summary/cog.parquet`: run `scripts/14_pull_probing_results.py` "
        "and `scripts/11_summarize_probing.py`."
    )
else:
    st.plotly_chart(plot_cog_overview(overview), width="stretch", key="home_cog_overview")
    st.caption(
        "Centre of gravity (CoG_norm) of the UPOS selectivity curve: linear probe, pretrained weights, first "
        "subword, evaluated on each model's own treebank (seed mean when several seeds exist). "
        "All models land in the middle-to-upper half of the network."
    )

st.subheader("Suggested demo route")
for number, (page, question) in enumerate(DEMO_ROUTE, start=1):
    st.markdown(f"{number}. **{page}**: {question}")
st.caption("Pages are in the sidebar on the left.")

with st.expander("Glossary"):
    for term, definition in GLOSSARY.items():
        st.markdown(f"**{term}**: {definition}")
