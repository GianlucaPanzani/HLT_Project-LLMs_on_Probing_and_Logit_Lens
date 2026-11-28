"""P8 comparison UI, discovered by the A5 sidebar router."""

import streamlit as st
from tabs.probe_comparison import METRICS, load_results, prepare_comparison, summarize_comparison
from tabs.takeaways import TAKEAWAY_ICON, probe_comparison_takeaway, short_label
from tabs.ui import PAGE_GUIDES, TREEBANK_LABELS

from viz.probing_plots import plot_probe_comparison

seed = 42

st.title("Linear vs MLP")

st.markdown(
    "Does a **more powerful probe** find more grammar, or does it just **memorise** more? "
    "Same frozen layers, a linear probe and a one-hidden-layer MLP."
)
st.caption("BERT and GPT-2 · pretrained · first subword · current-word UPOS · trained on EWT · no retraining.")
with st.expander("How to read this page"):
    st.markdown(PAGE_GUIDES["linear_vs_mlp"])

col1, _, col2, _ = st.columns([4,1,4,1])
with col1:
    eval_treebank = st.selectbox(
        label="Evaluation treebank",
        options=("ewt", "pud_en"),
        format_func=lambda value: TREEBANK_LABELS.get(value, value),
        key="probe_comparison_eval",
    )
with col2:
    depth_type = st.radio(
        label="Depth axis",
        options=("layer", "tau"),
        format_func={"layer": "Layer", "tau": "Relative depth (τ)"}.get,
        horizontal=True,
        key="probe_comparison_axis",
    )

try:
    comparison = prepare_comparison(load_results(), eval_treebank=eval_treebank, seed=seed)
    summary = summarize_comparison(comparison)
except (FileNotFoundError, OSError, ValueError) as err:
    st.error(f"Cannot compare linear and MLP: {err}")
    st.stop()

figure = plot_probe_comparison(comparison, summary, x=depth_type)
figure.update_layout(title=None, margin={"t": 70})

takeaway = probe_comparison_takeaway(comparison)
if takeaway:
    st.success(takeaway, icon=TAKEAWAY_ICON)

st.plotly_chart(
    figure_or_data=figure,
    width="stretch",
    key="probe_comparison_curves",
    config={"toImageButtonOptions": {"filename": f"linear_vs_mlp_{eval_treebank}_seed{seed}", "scale": 2}},
)
st.caption(
    f"Seed {seed}; no seed averaging. Delta = MLP − linear, in percentage points (pp). "
    "Layer 0 is the embedding baseline. CoG uses layers 1…L and clips negative weights only "
    "for CoG; undefined CoG is empty. Peaks include layer 0, with ties resolved to the first layer.",
)

st.subheader("Peaks and center of gravity")
st.dataframe(
    data=summary.assign(model=summary["model"].map(short_label))[
        ["model", "probe", "max_acc", "acc_peak_layer", "max_control_acc", "control_acc_peak_layer",
        "max_selectivity", "selectivity_peak_layer", "cog", "cog_norm"]
    ],
    hide_index=True,
    width="stretch",
    column_config={
        "model": st.column_config.TextColumn("Model"),
        "probe": st.column_config.TextColumn("Probe"),
        "max_acc": st.column_config.NumberColumn("Best UPOS acc.", format="%.3f"),
        "acc_peak_layer": st.column_config.NumberColumn("UPOS peak layer"),
        "max_control_acc": st.column_config.NumberColumn("Best control acc.", format="%.3f"),
        "control_acc_peak_layer": st.column_config.NumberColumn("Control peak layer"),
        "max_selectivity": st.column_config.NumberColumn("Best selectivity", format="%.3f"),
        "selectivity_peak_layer": st.column_config.NumberColumn("Selectivity peak layer"),
        "cog": st.column_config.NumberColumn("CoG (layer)", format="%.2f"),
        "cog_norm": st.column_config.NumberColumn("CoG_norm", format="%.3f"),
    },
)
st.download_button(
    label="Download peaks and CoG (CSV)",
    data=summary.to_csv(index=False),
    file_name=f"linear_vs_mlp_{eval_treebank}_seed{seed}_summary.csv",
    mime="text/csv",
    key="probe_comparison_summary_download",
)

st.subheader("Layer-matched differences")
st.dataframe(
    data=comparison.assign(model=comparison["model"].map(short_label))[
        ["model", "layer", "tau", "n_train", "n_eval"]
        + [f"delta_{metric}_pp" for metric in METRICS]
    ],
    hide_index=True,
    width="stretch",
    column_config={
        "model": st.column_config.TextColumn("Model"),
        "layer": st.column_config.NumberColumn("Layer"),
        "tau": st.column_config.NumberColumn("tau", format="%.2f"),
        "n_train": st.column_config.NumberColumn("Train rows", format="%d"),
        "n_eval": st.column_config.NumberColumn("Eval rows", format="%d"),
        "delta_acc_pp": st.column_config.NumberColumn("Δ UPOS acc. (pp)", format="%+.2f"),
        "delta_control_acc_pp": st.column_config.NumberColumn("Δ control acc. (pp)", format="%+.2f"),
        "delta_selectivity_pp": st.column_config.NumberColumn("Δ selectivity (pp)", format="%+.2f"),
    },
)
st.download_button(
    label="Download matched scores and deltas (CSV)",
    data=comparison.to_csv(index=False),
    file_name=f"linear_vs_mlp_{eval_treebank}_seed{seed}_layers.csv",
    mime="text/csv",
    key="probe_comparison_layers_download",
)

st.markdown(
    "**Reading the comparison.** Compare task gains with control gains at the same layer. "
    "A larger control gain lowers selectivity and is consistent with greater capacity to memorize "
    "arbitrary word-type labels. Selectivity is not an exact decomposition of linguistic knowledge "
    "and memorization. A higher CoG describes a shift in the curve's depth distribution, not more information."
)
st.caption(
    "Evidence: docs/results/ws1_probing.md, sections 5–6 (EWT, seed 42). "
    "Results concern these two fitted probes and this control task; they do not establish the absence "
    "of nonlinear linguistic information. No uncertainty or significance estimate is implied by one seed."
)
