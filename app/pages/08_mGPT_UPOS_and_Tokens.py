"""mGPT UPOS and Tokens: does the multilingual model fix the word category before the exact word, in EN and IT?"""

import streamlit as st
from tabs.takeaways import TAKEAWAY_ICON
from tabs.ui import PAGE_GUIDES
from tabs.upos_tokens import (
    LENS_NAMES,
    MGPT_SOURCES,
    MONOLINGUAL_SOURCES,
    SUMMARY_COLUMN_CONFIG_LABELS,
    load_lens_curve,
    plot_upos_vs_token,
    summary_table,
    upos_tokens_takeaway,
)

st.title("mGPT: word category before the exact word?")
st.markdown(
    "A lens turns every layer of **mGPT** into a guess for the next word. We score each guess twice: "
    "is it the **exact next token**, and does it at least have the **right part of speech** (UPOS)? If a "
    "model settles the kind of word before the word itself, the UPOS curve rises earlier than the token curve. "
    "Same model, two languages: English and Italian PUD sentences."
)
with st.expander("How to read this page"):
    st.markdown(PAGE_GUIDES["upos_tokens"])

curves = {}
errors = []
for source in MGPT_SOURCES:
    try:
        # Both languages must use the same lens: the first file found decides it.
        first_lens = next(iter(curves.values()))["lens"].iloc[0] if curves else None
        curve = load_lens_curve(source, lens=first_lens)
    except ValueError as error:
        errors.append(str(error))
        continue
    if curve is not None:
        curves[source] = curve

for message in errors:
    st.error(message)
if not curves:
    st.info(
        "No mGPT lens results found in `results/lens/` (`mgpt__pud_en.parquet`, `mgpt__pud_it.parquet`). "
        "Pull them from Hugging Face (see the run instructions) and reload the page."
    )
    st.stop()
missing = [source.label for source in MGPT_SOURCES if source not in curves]
if missing:
    st.info(f"Missing curve: {', '.join(missing)}. The page shows the available language only.")

compare = st.checkbox(
    "Add GPT-2 (EN) and GePpeTto (IT) as monolingual reference (thin lines)",
    value=False,
    key="upos_tokens_monolingual",
    help="Same lens, same PUD sentences, read from the monolingual models.",
)
lens = next(iter(curves.values()))["lens"].iloc[0]
lens_name = LENS_NAMES.get(lens, lens)
shown = dict(curves)
if compare:
    for source in MONOLINGUAL_SOURCES:
        try:
            reference = load_lens_curve(source, lens=lens)
        except ValueError as error:
            st.error(str(error))
            continue
        if reference is None:
            st.info(f"No lens results for {source.label}; reference not shown.")
        else:
            shown[source] = reference

summary = summary_table(shown)
takeaway = upos_tokens_takeaway(summary)
if takeaway:
    st.success(takeaway, icon=TAKEAWAY_ICON)

st.plotly_chart(
    plot_upos_vs_token(shown),
    width="stretch",
    config={"displaylogo": False},
    key="upos_tokens_chart",
)
st.caption(
    f"Lens: **{lens_name}** for every curve. "
    "Dashed: the layer's top-1 guess has the right part of speech (mapped with a UPOS lexicon built on the "
    "training treebank). Solid: it is exactly the next token. Blue = English, orange = Italian. "
    "Depth is relative, so 24-layer mGPT and 12-layer GPT-2 / GePpeTto share one axis."
)

st.subheader("When does each curve settle?")
st.dataframe(
    summary[list(SUMMARY_COLUMN_CONFIG_LABELS)],
    column_config={
        "curve": st.column_config.TextColumn(SUMMARY_COLUMN_CONFIG_LABELS["curve"]),
        "n_positions": st.column_config.NumberColumn(SUMMARY_COLUMN_CONFIG_LABELS["n_positions"], format="%d"),
        "upos_peak": st.column_config.NumberColumn(SUMMARY_COLUMN_CONFIG_LABELS["upos_peak"], format="percent"),
        "upos_layer": st.column_config.NumberColumn(SUMMARY_COLUMN_CONFIG_LABELS["upos_layer"], format="%d"),
        "token_peak": st.column_config.NumberColumn(SUMMARY_COLUMN_CONFIG_LABELS["token_peak"], format="percent"),
        "token_layer": st.column_config.NumberColumn(SUMMARY_COLUMN_CONFIG_LABELS["token_layer"], format="%d"),
        "num_layers": st.column_config.NumberColumn(SUMMARY_COLUMN_CONFIG_LABELS["num_layers"], format="%d"),
        "gap_tau": st.column_config.NumberColumn(
            SUMMARY_COLUMN_CONFIG_LABELS["gap_tau"],
            format="%+.2f",
            help="Token 90% layer minus UPOS 90% layer, as a fraction of the depth (positive: category first).",
        ),
    },
    hide_index=True,
    width="stretch",
)
st.caption(
    "\"90% layer\" = first layer whose accuracy reaches 90% of that curve's own maximum (not 90% accuracy). "
    f"Positions = next-token positions scored on the PUD sentences of that language; {lens_name} only."
)
