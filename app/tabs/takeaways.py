"""One-sentence "key takeaway" texts for the demo pages, computed from the data each page shows.

No Streamlit calls here: pages render the returned markdown with ``st.success``.
Every function returns ``None`` when the data it needs is missing, so a page can skip the box.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from tabs.ui import model_label

TAKEAWAY_ICON = ":material/lightbulb:"


def short_label(model: str) -> str:
    """Model label without the language suffix, e.g. ``BERT-base (EN)`` -> ``BERT-base``."""
    return model_label(model).split(" (")[0]


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def lens_takeaway(
    model: str,
    n_correct: int,
    n_scored: int,
    summary: Mapping[str, float],
    num_layers: int,
) -> str | None:
    """Accuracy at the last layer and the average commit layer for the sentence on screen."""
    mean_layer = summary.get("mean_layer", math.nan)
    mean_tau = summary.get("mean_tau", math.nan)
    if not n_scored or not np.isfinite(mean_layer):
        return None
    when = (
        "the next-word decision is made late, in the top quarter of the network"
        if mean_tau >= 0.75
        else "many positions are already decided well before the top layer"
    )
    return (
        f"On this sentence {model_label(model)} gets **{n_correct}/{n_scored}** next words right at the last layer "
        f"and settles on its final guess at layer **{mean_layer:.1f} of {num_layers}** on average: {when}."
    )


def probing_takeaway(figure: go.Figure, metric_label: str, metric: str) -> str | None:
    """Peak layer of each pretrained curve and, for selectivity, the ceiling of the random-weight curves.

    Parameters
    ----------
    figure
        Figure from ``tabs.probing._plot_curves``: traces named ``"<model label> · <init>"``, one point per
        layer 0..L in order (layer-0 reference lines end in ``"· layer 0"`` and are ignored).
    metric_label
        Display name of the metric, e.g. ``"Selectivity"``.
    metric
        Metric key (``"selectivity"``, ``"acc"`` or ``"control_acc"``).
    """
    peaks, random_max = [], []
    for trace in figure.data:
        name = trace.name or ""
        if name.endswith("layer 0") or trace.y is None or len(trace.y) == 0:
            continue
        values = np.asarray(trace.y, dtype=float)
        if name.endswith("· pretrained"):
            layer = int(np.nanargmax(values))
            peaks.append(f"layer {layer} of {len(values) - 1} for {name.split(' · ')[0]}")
        elif name.endswith("· random"):
            random_max.append(float(np.nanmax(values)))
    if not peaks:
        return None
    text = f"{metric_label} peaks at {_join(peaks)}."
    if metric == "selectivity" and random_max:
        text += (
            f" With random weights it never rises above **{max(random_max):.2f}**: the part-of-speech information "
            "comes from pretraining, not from the probe."
        )
    return text


def compression_takeaway(
    mapping: pd.DataFrame,
    teacher_cog: float,
    student_cog: float,
    teacher_peak: float,
    student_peak: float,
) -> str | None:
    """How often the CKA-best BERT layer equals the 1:2 guess, plus the CoG and peak comparison."""
    if not {"distilbert_layer", "rigid_bert_layer", "cka_best_bert_layer"} <= set(mapping.columns) or mapping.empty:
        return None
    offsets = (mapping["cka_best_bert_layer"] - mapping["rigid_bert_layer"]).abs()
    same = int(offsets.eq(0).sum())
    total = len(mapping)
    text = f"DistilBERT's layers line up with BERT's 1:2 guess for **{same} of {total}** layers"
    if same < total:
        missed = mapping.loc[offsets.gt(0), "distilbert_layer"].astype(int).astype(str).tolist()
        distance = "one layer" if int(offsets.max()) == 1 else f"up to {int(offsets.max())} layers"
        subject = f"layers {_join(missed)} best match" if len(missed) > 1 else f"layer {missed[0]} best matches"
        text += f"; {subject} a BERT layer {distance} away"
    text += "."
    if np.isfinite(teacher_cog) and np.isfinite(student_cog):
        direction = "deeper" if student_cog > teacher_cog else "shallower"
        text += (
            f" Grammar sits slightly {direction} in the student (CoG_norm {student_cog:.3f} vs {teacher_cog:.3f})"
        )
        if np.isfinite(teacher_peak) and np.isfinite(student_peak):
            if abs(student_peak - teacher_peak) < 0.0005:
                text += f" and its peak selectivity is about the same ({student_peak:.3f})"
            else:
                level = "lower" if student_peak < teacher_peak else "higher"
                text += f" and its peak selectivity is a little {level} ({student_peak:.3f} vs {teacher_peak:.3f})"
        text += "."
    return text


def crossling_takeaway(delta: pd.DataFrame | None, pair: str, pair_name: str) -> str | None:
    """Delta CoG of one pair on both evaluation sets, and whether its sign is stable."""
    if delta is None:
        return None
    column = "delta_cog_mean" if "delta_cog_mean" in delta.columns else "delta_cog"
    if not {"pair", "eval_set", column} <= set(delta.columns):
        return None
    rows = delta.loc[delta["pair"].eq(pair)].groupby("eval_set")[column].mean()
    own, pud = rows.get("own_test"), rows.get("pud")
    if own is None and pud is None:
        return None
    if own is None or pud is None:
        value, where = (own, "the own test sets") if own is not None else (pud, "PUD")
        side = "deeper" if value > 0 else "shallower"
        return (
            f"For {pair_name}, Italian grammar sits slightly {side} than English on {where} "
            f"(Delta CoG {value:+.3f}); the other evaluation set is not available yet."
        )
    if own * pud < 0:
        return (
            f"For {pair_name}, Italian and English sit at almost the same depth: Delta CoG is {own:+.3f} on the own "
            f"test sets and {pud:+.3f} on PUD, and the sign flips between the own test sets and PUD, "
            "so there is no consistent shift."
        )
    side = "deeper" if own > 0 else "shallower"
    return (
        f"For {pair_name}, Italian grammar sits slightly {side} than English on both evaluation sets "
        f"(Delta CoG {own:+.3f} on the own test sets, {pud:+.3f} on PUD), at most "
        f"{max(abs(own), abs(pud)):.1%} of the network's depth."
    )


def probe_comparison_takeaway(comparison: pd.DataFrame) -> str | None:
    """Best-accuracy gain of the MLP and the number of layers where its selectivity is lower."""
    needed = {"model", "mlp_acc", "linear_acc", "delta_selectivity_pp"}
    if not needed <= set(comparison.columns) or comparison.empty:
        return None
    gains, lower = [], []
    for model, rows in comparison.groupby("model", sort=False):
        gain = 100 * (rows["mlp_acc"].max() - rows["linear_acc"].max())
        gains.append(f"{gain:+.2f} pp ({short_label(model)})")
        lower.append((short_label(model), int(rows["delta_selectivity_pp"].lt(0).sum()), len(rows)))
    if all(count == total for _, count, total in lower):
        where = "at every layer" + (" in both models" if len(lower) == 2 else "")
    else:
        where = "at " + _join([f"{count}/{total} layers ({name})" for name, count, total in lower])
    return (
        f"A bigger probe mostly memorises: the MLP changes the best UPOS accuracy by only {_join(gains)}, "
        f"yet its selectivity is lower {where}."
    )
