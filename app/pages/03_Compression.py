"""Page 03: CKA and compression explorer (issue A5, owner Filippo).

UI body for the compression page. Helpers and cached loaders live in app/tabs/cka.py.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from tabs.cka import (
    CKA_DIR,
    MAPPING_COLUMN_CONFIG,
    PROBING_DIR,
    _compact_mapping_table,
    _format_mapping_table,
    _load_parquet,
    _parse_cka_filename,
)
from tabs.takeaways import TAKEAWAY_ICON, compression_takeaway
from tabs.ui import PAGE_GUIDES

import lib.paths
from viz.cka_plots import (
    plot_cka_heatmap,
    plot_selectivity_comparison,
    plot_selectivity_comparison_plotly,
)
from ws2_compression.mapping import (
    build_layer_mapping_table,
    compute_cog_comparison,
)

_SHORT_NAMES = {"bert": "BERT", "distilbert": "DistilBERT"}


def _short_name(model: str) -> str:
    """Display name for a registry key, e.g. ``distilbert`` -> ``DistilBERT``."""
    return _SHORT_NAMES.get(model, model.upper())


st.title("Compression: BERT vs DistilBERT")
st.markdown(
    "DistilBERT is a **6-layer student** trained to imitate **12-layer BERT**, so the natural guess is that "
    "student layer *l* matches teacher layer *2l*. Does that **1:2 map** survive distillation? We check it twice: "
    "do the layers **look alike** (CKA similarity of their hidden states) and do they **encode grammar alike** "
    "(part-of-speech probing)?"
)

with st.expander("How to read this page"):
    st.markdown(PAGE_GUIDES["compression"])

# -------------------------------------------------------------------------
# 1. Check and Load CKA Results
# -------------------------------------------------------------------------
if not CKA_DIR.is_dir():
    st.info(
        f"No CKA results directory found at `{CKA_DIR}`. "
        "Run `PYTHONPATH=src python scripts/20_cka.py --model-a bert --model-b distilbert` "
        "to compute the CKA similarity matrix."
    )
    st.stop()

cka_files = sorted(CKA_DIR.glob("*.parquet"))
if not cka_files:
    st.info(
        f"No CKA results found in `{CKA_DIR}`. "
        "Run `PYTHONPATH=src python scripts/20_cka.py --model-a bert --model-b distilbert` "
        "to generate the CKA matrix."
    )
    st.stop()

col_file, col_opt1, col_opt2 = st.columns([2, 1, 1])

with col_file:
    if len(cka_files) > 1:
        selected_cka_file = st.selectbox(
            "CKA Matrix File",
            cka_files,
            index=0,
            format_func=lambda p: p.name,
            key="cka_selected_file",
        )
    else:
        selected_cka_file = cka_files[0]
        st.caption(f"Loaded CKA matrix: `{selected_cka_file.name}`")

model_a, model_b, cka_tb = _parse_cka_filename(selected_cka_file)

with col_opt1:
    mark_diagonal = st.checkbox(
        "Mark the 1:2 guess",
        value=True,
        help="Highlight cells where Model A layer = 2 * Model B layer with a solid red border.",
        key="cka_mark_diag",
    )

with col_opt2:
    mark_best = st.checkbox(
        "Mark the best match",
        value=True,
        help="Highlight the Model A layer with highest CKA for each Model B layer with a dashed blue border.",
        key="cka_mark_best",
    )

try:
    cka_df = _load_parquet(selected_cka_file)
except Exception as err:
    st.error(f"Failed to read CKA parquet `{selected_cka_file.name}`: {err}")
    st.stop()

req_cka_cols = {"layer_a", "layer_b", "cka"}
if not req_cka_cols.issubset(cka_df.columns):
    st.error(f"CKA file missing required columns: {req_cka_cols - set(cka_df.columns)}")
    st.stop()

# -------------------------------------------------------------------------
# 2. CKA Heatmap
# -------------------------------------------------------------------------
takeaway_slot = st.empty()
st.subheader("1 · Do the layers look alike?")

try:
    fig_mpl, fig_plotly = plot_cka_heatmap(
        cka_df,
        model_a_name=_short_name(model_a),
        model_b_name=_short_name(model_b),
        mark_diagonal=mark_diagonal,
        mark_best=mark_best,
    )
except Exception as err:
    st.error(f"Error generating CKA heatmap: {err}")
    st.stop()

if fig_plotly is not None:
    fig_plotly.update_layout(title=None, width=None, height=620, margin={"t": 20})
    fig_plotly.update_traces(texttemplate=None, text=None, hovertemplate=(
        f"{_short_name(model_b)} layer %{{x}} · {_short_name(model_a)} layer %{{y}}<br>CKA %{{z:.3f}}<extra></extra>"
    ))
    # Cell values as a separate text layer: white on dark cells, near-black on bright ones (readable on a projector).
    heat = fig_plotly.data[0]
    cells = [(x, y, z) for y, row in zip(heat.y, heat.z, strict=True) for x, z in zip(heat.x, row, strict=True)]
    fig_plotly.add_trace(go.Scatter(
        x=[x for x, _, _ in cells],
        y=[y for _, y, _ in cells],
        mode="text",
        text=[f"{z:.2f}" for _, _, z in cells],
        textfont={"size": 13, "color": ["#ffffff" if z < 0.55 else "#111827" for _, _, z in cells]},
        hoverinfo="skip",
        showlegend=False,
    ))
    st.plotly_chart(fig_plotly, width="stretch", key="cka_heatmap_plotly")
else:
    st.pyplot(fig_mpl, clear_figure=True)

st.caption(
    "Each cell compares one DistilBERT layer (column) with one BERT layer (row); 1 = identical representations. "
    "**Red box**: the 1:2 guess (BERT layer = 2 × DistilBERT layer). **Blue dashed box**: the BERT layer that is "
    "really the most similar. Where both boxes coincide, the 1:2 map holds."
)

# -------------------------------------------------------------------------
# 3. Probing Results & Selectivity Curves
# -------------------------------------------------------------------------
st.divider()
st.subheader("2 · Do they encode grammar alike?")

probing_bert_path = lib.paths.probing_result_path(model_a, cka_tb, "linear", "pretrained", "first")
probing_distil_path = lib.paths.probing_result_path(model_b, cka_tb, "linear", "pretrained", "first")

if not probing_bert_path.is_file() or not probing_distil_path.is_file():
    alt_bert = sorted(PROBING_DIR.glob(f"{model_a}__*.parquet")) if PROBING_DIR.is_dir() else []
    alt_distil = sorted(PROBING_DIR.glob(f"{model_b}__*.parquet")) if PROBING_DIR.is_dir() else []

    if alt_bert and alt_distil:
        probing_bert_path = alt_bert[0]
        probing_distil_path = alt_distil[0]
    else:
        st.info(
            f"Probing results for `{model_a}` and/or `{model_b}` not found in `{PROBING_DIR}`. "
            "Run `PYTHONPATH=src python scripts/14_pull_probing_results.py` to download probing results "
            "or train probes to display selectivity curves and layer mapping comparison."
        )
        st.stop()

try:
    probing_bert = _load_parquet(probing_bert_path)
    probing_distil = _load_parquet(probing_distil_path)
except Exception as err:
    st.info(f"Could not load probing results: {err}")
    st.stop()

treebank = cka_tb if cka_tb in probing_bert["eval_treebank"].values else "ewt"
probe_type = "linear"
init_type = "pretrained"
pooling_type = "first"

try:
    cog = compute_cog_comparison(
        probing_bert,
        probing_distil,
        treebank=treebank,
        probe=probe_type,
        init=init_type,
        pooling=pooling_type,
    )
except (ValueError, KeyError) as err:
    st.info(f"Could not compute CoG comparison with current probing settings: {err}")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
b_cog = cog["bert_cog_norm"]
d_cog = cog["distilbert_cog_norm"]
delta_cog = d_cog - b_cog if np.isfinite(d_cog) and np.isfinite(b_cog) else np.nan

m1.metric(
    f"{_short_name(model_a)} CoG_norm",
    f"{b_cog:.3f}" if np.isfinite(b_cog) else "N/A",
    help="Where grammar sits on average: 0 = first layer, 1 = last layer (selectivity-weighted mean depth).",
)
m2.metric(
    f"{_short_name(model_b)} CoG_norm",
    f"{d_cog:.3f}" if np.isfinite(d_cog) else "N/A",
    help="Where grammar sits on average: 0 = first layer, 1 = last layer (selectivity-weighted mean depth).",
)
m3.metric(
    f"Shift ({_short_name(model_b)} − {_short_name(model_a)})",
    f"{delta_cog:+.3f}" if np.isfinite(delta_cog) else "N/A",
    help="Positive: grammar sits slightly deeper in the student.",
)
max_b = float(np.max(cog["bert_selectivity"])) if len(cog["bert_selectivity"]) > 0 else np.nan
max_d = float(np.max(cog["distilbert_selectivity"])) if len(cog["distilbert_selectivity"]) > 0 else np.nan
m4.metric(
    "Peak selectivity",
    f"{max_b:.3f} / {max_d:.3f}",
    help=f"Highest selectivity reached by {_short_name(model_a)} / {_short_name(model_b)}.",
)

fig_sel_plotly = plot_selectivity_comparison_plotly(
    cog["bert_selectivity"],
    cog["bert_tau"],
    cog["distilbert_selectivity"],
    cog["distilbert_tau"],
    bert_cog_norm=cog["bert_cog_norm"],
    distil_cog_norm=cog["distilbert_cog_norm"],
    model_a_name=f"{_short_name(model_a)} (L=12)",
    model_b_name=f"{_short_name(model_b)} (L=6)",
)

if fig_sel_plotly is not None:
    fig_sel_plotly.update_layout(title=None, margin={"t": 40}, xaxis_title="Relative depth (0 = first layer, 1 = last)")
    st.plotly_chart(fig_sel_plotly, width="stretch", key="cka_sel_plotly")
else:
    fig_sel_mpl = plot_selectivity_comparison(
        cog["bert_selectivity"],
        cog["bert_tau"],
        cog["distilbert_selectivity"],
        cog["distilbert_tau"],
        bert_cog_norm=cog["bert_cog_norm"],
        distil_cog_norm=cog["distilbert_cog_norm"],
    )
    st.pyplot(fig_sel_mpl, clear_figure=True)

st.caption(
    "Selectivity = part-of-speech accuracy minus control-task accuracy (how much real grammar the probe reads, "
    "beyond memorising words). Both models are drawn on the same relative depth axis (0 = first layer, "
    "1 = last layer); dashed lines mark each model's centre of gravity."
)

# -------------------------------------------------------------------------
# 4. Layer Mapping Comparison Table
# -------------------------------------------------------------------------
st.subheader("3 · Layer by layer: the 1:2 guess vs the best match")

try:
    mapping_df = build_layer_mapping_table(
        probing_bert,
        probing_distil,
        cka_df,
        treebank=treebank,
        probe=probe_type,
        init=init_type,
        pooling=pooling_type,
    )
    takeaway = compression_takeaway(mapping_df, b_cog, d_cog, max_b, max_d)
    if takeaway:
        takeaway_slot.success(takeaway, icon=TAKEAWAY_ICON)
    st.dataframe(
        _compact_mapping_table(mapping_df),
        column_config=MAPPING_COLUMN_CONFIG,
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "✓ = the most CKA-similar BERT layer is exactly the 1:2 guess. Δ selectivity = DistilBERT layer "
        "minus the matched BERT layer (negative: the student is slightly less selective)."
    )
    st.download_button(
        "Download the full mapping table (CSV)",
        _format_mapping_table(mapping_df).to_csv(index=False),
        file_name="bert_vs_distilbert_layer_mapping.csv",
        key="cka_mapping_download",
    )
except Exception as err:
    st.info(f"Could not build layer mapping table: {err}")

# -------------------------------------------------------------------------
# 5. Static Publication Figures Expander
# -------------------------------------------------------------------------
with st.expander("Static publication figures (matplotlib)", expanded=False):
    col_fig1, col_fig2 = st.columns(2)
    with col_fig1:
        st.pyplot(fig_mpl, clear_figure=False)
    with col_fig2:
        fig_sel_mpl2 = plot_selectivity_comparison(
            cog["bert_selectivity"],
            cog["bert_tau"],
            cog["distilbert_selectivity"],
            cog["distilbert_tau"],
            bert_cog_norm=cog["bert_cog_norm"],
            distil_cog_norm=cog["distilbert_cog_norm"],
        )
        st.pyplot(fig_sel_mpl2, clear_figure=False)
