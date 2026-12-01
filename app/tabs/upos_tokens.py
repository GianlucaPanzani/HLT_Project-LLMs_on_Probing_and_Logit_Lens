"""Helpers for the "mGPT UPOS and Tokens" page: exact next token vs its word category, layer by layer.

Reads the aggregate lens results of ``docs/CONTRACTS.md`` section 9.3 (and the bounded mGPT run of
section 9.6). No Streamlit calls here: the page renders what these functions return.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from lib.paths import lens_result_path
from tabs.ui import model_label
from viz.lens_plots import compute_commitment_layer

LENS_COLUMNS = ("layer", "L", "tau", "top1_acc", "upos_top1_acc", "n_positions")
LANGUAGE_COLORS = {"EN": "#2563eb", "IT": "#d97706"}
DATASET_LANGUAGE = {"pud_en": "EN", "pud_it": "IT"}


@dataclass(frozen=True)
class CurveSource:
    """One aggregate lens curve: a model evaluated on one PUD side."""

    model: str
    dataset: str

    @property
    def language(self) -> str:
        return DATASET_LANGUAGE.get(self.dataset, self.dataset)

    @property
    def label(self) -> str:
        return f"{model_label(self.model).split(' (')[0]} · {self.language}"


MGPT_SOURCES = (CurveSource("mgpt", "pud_en"), CurveSource("mgpt", "pud_it"))
MONOLINGUAL_SOURCES = (CurveSource("gpt2", "pud_en"), CurveSource("geppetto", "pud_it"))


LENS_PREFERENCE = ("logit", "tuned")
LENS_NAMES = {"logit": "logit lens", "tuned": "tuned lens", "jacobian": "Jacobian lens"}


def load_lens_curve(source: CurveSource, lens: str | None = None) -> pd.DataFrame | None:
    """Rows of one lens from an aggregate lens file, sorted by layer.

    Parameters
    ----------
    source
        Model and PUD side to read.
    lens
        Lens to keep. ``None`` keeps the first of ``LENS_PREFERENCE`` present in the file (the mGPT run
        only has the tuned lens).

    Returns
    -------
    pd.DataFrame or None
        Columns of ``LENS_COLUMNS`` plus ``lens``; ``None`` when the file does not exist.

    Raises
    ------
    ValueError
        If the file lacks a required column or has no rows for the requested lens.
    """
    path = lens_result_path(source.model, source.dataset)
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    missing = [column for column in (*LENS_COLUMNS, "lens") if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} lacks columns {missing}")
    available = frame["lens"].unique().tolist()
    if lens is None:
        lens = next((name for name in LENS_PREFERENCE if name in available), None)
    if lens not in available:
        raise ValueError(f"{path.name} has no '{lens}' rows (lenses in the file: {available})")
    rows = frame.loc[frame["lens"].eq(lens), [*LENS_COLUMNS, "lens"]]
    return rows.sort_values("layer").reset_index(drop=True)


def stabilization(curve: pd.Series | np.ndarray) -> tuple[int | None, float]:
    """First layer reaching 90% of the curve's own maximum, and that maximum.

    Uses ``viz.lens_plots.compute_commitment_layer`` (the project's "early threshold crossing", contract 9.6).
    Null values count as 0. Returns ``(None, max)`` when the curve never rises above 0.
    """
    values = np.nan_to_num(np.asarray(curve, dtype=float), nan=0.0)
    layer, _tau, peak = compute_commitment_layer(values)
    if peak <= 0:
        return None, peak
    return layer, peak


def summary_table(curves: dict[CurveSource, pd.DataFrame]) -> pd.DataFrame:
    """One row per curve: sample size, peaks and the 90%-of-peak layer for token and UPOS accuracy."""
    rows = []
    for source, curve in curves.items():
        num_layers = int(curve["L"].iloc[0])
        token_layer, token_peak = stabilization(curve["top1_acc"])
        upos_layer, upos_peak = stabilization(curve["upos_top1_acc"])
        rows.append(
            {
                "curve": source.label,
                "n_positions": int(curve["n_positions"].iloc[-1]),
                "num_layers": num_layers,
                "token_peak": token_peak,
                "token_layer": token_layer,
                "upos_peak": upos_peak,
                "upos_layer": upos_layer,
                "gap_tau": (token_layer - upos_layer) / num_layers
                if token_layer is not None and upos_layer is not None
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_upos_vs_token(curves: dict[CurveSource, pd.DataFrame]) -> go.Figure:
    """Token and UPOS accuracy of a lens over relative depth, one colour per language.

    Solid line: exact next token; dashed line: its UPOS. mGPT curves are thick, reference models thin.
    All curves should come from the same lens (the page passes the mGPT lens to the references).
    """
    figure = go.Figure()
    for source, curve in curves.items():
        color = LANGUAGE_COLORS.get(source.language, "#6b7280")
        width = 3 if source.model == "mgpt" else 1.5
        hover = [
            f"layer {layer}/{num}" for layer, num in zip(curve["layer"], curve["L"], strict=True)
        ]
        for column, name, dash in (("upos_top1_acc", "word category (UPOS)", "dash"), ("top1_acc", "exact token", "solid")):
            figure.add_trace(
                go.Scatter(
                    x=curve["tau"],
                    y=curve[column],
                    mode="lines+markers" if source.model == "mgpt" else "lines",
                    name=f"{source.label} · {name}",
                    line={"color": color, "dash": dash, "width": width},
                    marker={"size": 5},
                    opacity=1.0 if source.model == "mgpt" else 0.55,
                    customdata=hover,
                    hovertemplate=f"{source.label} · {name}<br>%{{customdata}}<br>accuracy %{{y:.1%}}<extra></extra>",
                )
            )
    figure.update_layout(
        height=480,
        margin={"t": 60},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hovermode="closest",
        xaxis_title="Relative depth (0 = input, 1 = last layer)",
        yaxis_title="Accuracy of the layer's top-1 guess",
    )
    figure.update_xaxes(range=[0, 1.0])
    figure.update_yaxes(tickformat=".0%", rangemode="tozero")
    return figure


def upos_tokens_takeaway(summary: pd.DataFrame) -> str | None:
    """Per language: at which layer UPOS and exact-token accuracy reach 90% of their peaks (mGPT rows only)."""
    sentences = []
    for row in summary.itertuples():
        if not row.curve.startswith("mGPT"):
            continue
        language = "English" if row.curve.endswith("EN") else "Italian"
        if row.upos_layer is None or row.token_layer is None:
            continue
        if row.upos_layer < row.token_layer:
            order = f"the word category reaches 90% of its peak first (layer {row.upos_layer} vs {row.token_layer} of {row.num_layers})"
        elif row.upos_layer > row.token_layer:
            order = f"the exact token reaches 90% of its peak first (layer {row.token_layer} vs {row.upos_layer} of {row.num_layers})"
        else:
            order = f"both reach 90% of their peak at the same layer ({row.token_layer} of {row.num_layers})"
        sentences.append(
            f"In **{language}**, {order}; final peaks: UPOS {row.upos_peak:.0%}, exact token {row.token_peak:.0%}."
        )
    if not sentences:
        return None
    return " ".join(sentences)


SUMMARY_COLUMN_CONFIG_LABELS = {
    "curve": "Model · language",
    "n_positions": "Positions",
    "upos_peak": "UPOS peak",
    "upos_layer": "UPOS 90% layer",
    "token_peak": "Token peak",
    "token_layer": "Token 90% layer",
    "num_layers": "Layers (L)",
    "gap_tau": "Gap (τ)",
}
