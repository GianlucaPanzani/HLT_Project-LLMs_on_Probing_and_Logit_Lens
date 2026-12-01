"""Page 01: live lens heatmap (issue A5, owner Matteo).

UI body for the lens heatmap page. Helpers and cached loaders live in app/tabs/lens_heatmap.py.
"""

from __future__ import annotations

import streamlit as st
from tabs.lens_heatmap import (
    DEFAULT_SENTENCES,
    LENSES,
    MAX_TOKENS,
    METRICS,
    MODELS,
    _build_heatmap,
    compute_lens_grid,
    load_lens_model,
    load_lens_params,
)
from tabs.lens_insights import EXAMPLES, commit_layers, commit_summary, plot_commit_layers
from tabs.takeaways import TAKEAWAY_ICON, lens_takeaway
from tabs.ui import PAGE_GUIDES, model_label

from lib.registry import get_model_spec

st.title("Lens Heatmap")
st.markdown(
    "What would the model predict next **if it stopped at each layer**? Type a sentence and watch the "
    "prediction form from the bottom layer to the top."
)
with st.expander("How to read this heatmap"):
    st.markdown(PAGE_GUIDES["lens"])

col_model, col_lens, col_metric = st.columns(3)
with col_model:
    model_key = st.selectbox(
        "Model",
        MODELS,
        format_func=model_label,
        key="lens_model",
    )
with col_lens:
    lens = st.radio(
        "Lens",
        LENSES,
        format_func=str.capitalize,
        horizontal=True,
        key="lens_type",
    )
with col_metric:
    metric = st.radio(
        "Color",
        METRICS,
        format_func=lambda m: "Entropy" if m == "entropy" else "KL to final",
        horizontal=True,
        key="lens_metric",
    )

text_key = f"lens_text_{model_key}"
st.session_state.setdefault(text_key, DEFAULT_SENTENCES.get(model_key, ""))
examples = EXAMPLES.get(model_key, {})


def _use_example() -> None:
    choice = st.session_state.get(f"lens_example_{model_key}")
    if choice in examples:
        st.session_state[text_key] = examples[choice]


col_text, col_example = st.columns([3, 1])
with col_example:
    st.selectbox(
        "Example sentences",
        ["Your own sentence", *examples],
        key=f"lens_example_{model_key}",
        on_change=_use_example,
    )
with col_text:
    text = st.text_area(
        "Sentence (whitespace-separated words)",
        height=80,
        key=text_key,
    )

if not text.strip():
    st.info("Enter a sentence to run the lens.")
    st.stop()

words = text.strip().split()
if len(words) > MAX_TOKENS:
    st.warning(f"Input has {len(words)} words; only the first {MAX_TOKENS} are encoded.")

params, lens_error = load_lens_params(model_key, lens)
if lens_error:
    st.warning(lens_error)
    st.stop()

model, tokenizer, _meta = load_lens_model(model_key)

with st.spinner("Running lens…"):
    try:
        x_ticks, _input_toks, next_toks, top1_text, ent_grid, kl_grid, truncated = compute_lens_grid(
            model, tokenizer, words[:MAX_TOKENS], lens, params
        )
    except ValueError as err:
        st.error(str(err))
        st.stop()

spec = get_model_spec(model_key)
expected_rows = int(spec["num_layers"]) + 1
if ent_grid.shape[0] != expected_rows:
    st.warning(
        f"Expected {expected_rows} layers (0…L) but the lens returned {ent_grid.shape[0]} rows. "
        "Check model and checkpoint compatibility."
    )

if truncated:
    st.warning(f"Sequence truncated to {MAX_TOKENS} subword tokens (plus BOS).")

final_preds = top1_text[-1]
n_scored = sum(1 for g in next_toks if g != "—")
n_correct = sum(
    1 for pred, gold in zip(final_preds, next_toks, strict=True) if gold != "—" and pred == gold
)
num_layers = len(top1_text) - 1
commits = commit_layers(top1_text)
summary = commit_summary(commits, num_layers)
takeaway = lens_takeaway(model_key, n_correct, n_scored, summary, num_layers)
if takeaway:
    st.success(takeaway, icon=TAKEAWAY_ICON)

z_grid = ent_grid if metric == "entropy" else kl_grid
fig = _build_heatmap(
    x_ticks, next_toks, top1_text, z_grid, metric, kl_grid, ent_grid, lens=lens
)
st.plotly_chart(
    fig,
    width="stretch",
    config={"scrollZoom": True, "displaylogo": False},
    key="lens_heatmap_chart",
)
if n_scored:
    st.caption(f"Final layer: **{n_correct}/{n_scored}** correct top-1 predictions.")

st.subheader("When does the model make up its mind?")
labels = [f"{inp} → {gold}" for inp, gold in zip(_input_toks, next_toks, strict=True)]
correct = [gold != "—" and pred == gold for pred, gold in zip(final_preds, next_toks, strict=True)]
st.plotly_chart(
    plot_commit_layers(labels, commits, correct, num_layers),
    width="stretch",
    config={"displaylogo": False},
    key="lens_commit_chart",
)
st.caption(
    f"Each bar is the first layer from which the {lens} lens already gives the **final** prediction and never "
    f"changes it again (green = that prediction is the correct next word). On average the model locks in at "
    f"layer **{summary['mean_layer']:.1f}** of {num_layers} (relative depth {summary['mean_tau']:.2f}); "
    f"**{summary['early_share']:.0%}** of positions are decided before the last quarter of the network. "
    "Easy, predictable words (fixed phrases, function words) usually lock in earlier."
)
