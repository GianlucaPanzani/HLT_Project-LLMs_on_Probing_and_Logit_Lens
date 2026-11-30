"""Tab 4: cross-linguistic dashboard (issue A4)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib.paths import ROOT, probing_result_path
from tabs.ui import model_label
from ws3_crossling.delta_cog import PAIRS, ModelPair, delta_cog, selectivity_curves

PAIR_IDS: tuple[str, ...] = tuple(p.pair for p in PAIRS)
EVAL_SETS: dict[str, str] = {"own_test": "Own test (EWT / ISDT)", "pud": "PUD (EN / IT)"}
METRICS: dict[str, str] = {
    "selectivity": "Selectivity",
    "acc_task": "UPOS accuracy",
    "acc_control": "Control accuracy",
}
PROBE_DEFAULTS = {"probe": "linear", "init": "pretrained", "pooling": "first"}
COG_DESCRIPTION = (
    "CoG_norm is the selectivity-weighted mean relative depth: the sum of tau times selectivity "
    "over layers 1..L divided by the sum of selectivity (negative selectivity clipped to 0). "
    "It is the centre of mass of the curve, not the depth of its peak. "
    "Delta CoG = CoG_norm(IT) - CoG_norm(EN): negative means English sits slightly deeper."
)


def _pair_spec(pair_id: str) -> ModelPair:
    for spec in PAIRS:
        if spec.pair == pair_id:
            return spec
    raise KeyError(pair_id)


def _eval_treebanks(spec: ModelPair, eval_set: str) -> tuple[str, str]:
    if eval_set == "own_test":
        return spec.en_eval_own, spec.it_eval_own
    if eval_set == "pud":
        return spec.en_eval_pud, spec.it_eval_pud
    raise ValueError(f"Unknown eval_set: {eval_set}")


def _filter_curves(
    curves: pd.DataFrame,
    *,
    model: str,
    train_treebank: str,
    eval_treebank: str,
    probe: str,
    init: str,
    pooling: str,
) -> pd.DataFrame:
    mask = (
        (curves["model"] == model)
        & (curves["train_treebank"] == train_treebank)
        & (curves["eval_treebank"] == eval_treebank)
        & (curves["probe"] == probe)
        & (curves["init"] == init)
        & (curves["pooling"] == pooling)
    )
    return curves.loc[mask].sort_values("layer")


def _accuracy_curve(
    results: pd.DataFrame,
    *,
    model: str,
    train_treebank: str,
    eval_treebank: str,
    task: str,
    probe: str,
    init: str,
    pooling: str,
) -> pd.DataFrame:
    mask = (
        (results["model"] == model)
        & (results["train_treebank"] == train_treebank)
        & (results["eval_treebank"] == eval_treebank)
        & (results["probe"] == probe)
        & (results["init"] == init)
        & (results["pooling"] == pooling)
        & (results["task"] == task)
    )
    subset = results.loc[mask, ["layer", "L", "tau", "acc"]]
    if subset.empty:
        return pd.DataFrame()
    return subset.groupby("layer", as_index=False)[["tau", "acc", "L"]].mean(numeric_only=True)


@st.cache_data(show_spinner="Loading probing results…")
def _load_probing_results() -> pd.DataFrame | None:
    probing_dir = probing_result_path("gpt2", "ewt", "linear", "pretrained", "first").parent
    if not probing_dir.is_dir():
        return None
    paths = sorted(probing_dir.glob("*.parquet"))
    if not paths:
        return None
    return pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)


@st.cache_data(show_spinner="Building selectivity curves…")
def _load_curves(results: pd.DataFrame) -> pd.DataFrame:
    return selectivity_curves(results)


@st.cache_data(show_spinner="Loading Delta CoG summary…")
def _load_delta_table() -> pd.DataFrame | None:
    delta_path = ROOT / "results" / "summary" / "delta_cog.parquet"
    if delta_path.is_file():
        return pd.read_parquet(delta_path)
    cog_path = ROOT / "results" / "summary" / "cog.parquet"
    if not cog_path.is_file():
        return None
    summary = pd.read_parquet(cog_path)
    return _partial_delta(summary)


def _partial_delta(summary: pd.DataFrame) -> pd.DataFrame | None:
    """Delta CoG for every pair whose English and Italian summaries both exist.

    ``delta_cog`` raises as soon as one pair is missing; computing pair by pair keeps the available ones,
    so the page still shows a table when, for example, only the paired BERT models were pulled.

    Returns
    -------
    The rows of the available pairs, or None when no pair is complete.
    """
    parts = []
    for spec in PAIRS:
        try:
            parts.append(delta_cog(summary, pairs=(spec,), probe=PROBE_DEFAULTS["probe"]))
        except ValueError:
            continue
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def _series_for_metric(
    curves: pd.DataFrame,
    results: pd.DataFrame,
    metric: str,
    *,
    model: str,
    train_treebank: str,
    eval_treebank: str,
) -> pd.DataFrame:
    probe = PROBE_DEFAULTS["probe"]
    init = PROBE_DEFAULTS["init"]
    pooling = PROBE_DEFAULTS["pooling"]
    if metric == "selectivity":
        return _filter_curves(
            curves,
            model=model,
            train_treebank=train_treebank,
            eval_treebank=eval_treebank,
            probe=probe,
            init=init,
            pooling=pooling,
        )
    task = "upos" if metric == "acc_task" else "control"
    return _accuracy_curve(
        results,
        model=model,
        train_treebank=train_treebank,
        eval_treebank=eval_treebank,
        task=task,
        probe=probe,
        init=init,
        pooling=pooling,
    )


def _plot_en_it(
    en_df: pd.DataFrame,
    it_df: pd.DataFrame,
    metric: str,
    *,
    title: str,
) -> go.Figure:
    y_col = "selectivity" if metric == "selectivity" else "acc"
    fig = go.Figure()
    if not en_df.empty:
        fig.add_trace(
            go.Scatter(
                x=en_df["tau"],
                y=en_df[y_col],
                mode="lines",
                name="EN",
                line={"color": "#2563eb", "width": 2},
            )
        )
        if metric == "selectivity":
            cog = float(en_df["cog_norm"].iloc[0])
            fig.add_vline(x=cog, line_dash="dash", line_color="#2563eb", opacity=0.6)
    if not it_df.empty:
        fig.add_trace(
            go.Scatter(
                x=it_df["tau"],
                y=it_df[y_col],
                mode="lines",
                name="IT",
                line={"color": "#ea580c", "width": 2},
            )
        )
        if metric == "selectivity":
            cog = float(it_df["cog_norm"].iloc[0])
            fig.add_vline(x=cog, line_dash="dash", line_color="#ea580c", opacity=0.6)
    fig.update_layout(
        title=title,
        xaxis_title="τ (relative depth)",
        yaxis_title=METRICS[metric],
        xaxis={"range": [0, 1]},
        height=420,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    if metric == "selectivity":
        fig.add_annotation(
            text="Dashed lines: CoG_norm",
            xref="paper",
            yref="paper",
            x=0,
            y=-0.18,
            showarrow=False,
            font={"size": 11},
        )
    return fig


def _format_delta_table(delta: pd.DataFrame) -> pd.DataFrame:
    if "delta_cog_mean" in delta.columns:
        cols = [
            "pair",
            "kind",
            "eval_set",
            "cog_norm_en_mean",
            "cog_norm_it_mean",
            "delta_cog_mean",
            "delta_cog_std",
            "n_seeds",
        ]
        view = delta[[c for c in cols if c in delta.columns]].copy()
        for col in ("cog_norm_en_mean", "cog_norm_it_mean", "delta_cog_mean", "delta_cog_std"):
            if col in view.columns:
                view[col] = view[col].map(lambda x: round(float(x), 4) if pd.notna(x) else None)
        return view
    cols = ["pair", "kind", "eval_set", "cog_norm_en", "cog_norm_it", "delta_cog"]
    view = delta[[c for c in cols if c in delta.columns]].copy()
    for col in ("cog_norm_en", "cog_norm_it", "delta_cog"):
        if col in view.columns:
            view[col] = view[col].map(lambda x: round(float(x), 4))
    return view

def _seed_coverage(
    results: pd.DataFrame,
    *,
    model: str,
    train_treebank: str,
    eval_treebank: str,
) -> dict[str, object]:
    """Seeds and sample sizes behind one displayed curve.

    Parameters
    ----------
    results
        Concatenated probing parquet (CONTRACTS.md section 6).
    model, train_treebank, eval_treebank
        Configuration of the curve; probe, init and pooling come from PROBE_DEFAULTS.

    Returns
    -------
    Empty dict when no row matches, otherwise ``seeds`` (sorted list of int), ``n_seeds``,
    ``n_train_min``, ``n_train_max`` and ``n_eval`` (int or None when the column is absent).
    """
    mask = (
        (results["model"] == model)
        & (results["train_treebank"] == train_treebank)
        & (results["eval_treebank"] == eval_treebank)
        & (results["probe"] == PROBE_DEFAULTS["probe"])
        & (results["init"] == PROBE_DEFAULTS["init"])
        & (results["pooling"] == PROBE_DEFAULTS["pooling"])
        & (results["task"].isin(["upos", "control"]))
    )
    subset = results.loc[mask]
    if subset.empty:
        return {}
    seeds = sorted(int(seed) for seed in subset["seed"].dropna().unique())

    def _int_or_none(column: str, how: str) -> int | None:
        if column not in subset.columns or subset[column].dropna().empty:
            return None
        return int(getattr(subset[column], how)())

    return {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "n_train_min": _int_or_none("n_train", "min"),
        "n_train_max": _int_or_none("n_train", "max"),
        "n_eval": _int_or_none("n_eval", "max"),
    }


def _coverage_caption(
    label: str,
    model: str,
    train_treebank: str,
    eval_treebank: str,
    coverage: dict[str, object],
) -> str:
    """One-line description of the seeds and sample sizes behind a curve."""
    head = f"{label}: `{model}`, probe trained on `{train_treebank}`, evaluated on `{eval_treebank}`"
    if not coverage:
        return f"{head}: no probing rows."
    seeds = ", ".join(str(seed) for seed in coverage["seeds"])
    parts = [f"seeds {seeds} ({'mean over ' + str(coverage['n_seeds']) if coverage['n_seeds'] > 1 else 'single seed'})"]
    n_min, n_max = coverage["n_train_min"], coverage["n_train_max"]
    if n_min is not None:
        sample = f"{n_min:,}" if n_min == n_max else f"{n_min:,}-{n_max:,}"
        parts.append(f"train sample {sample} rows (max_train_rows cap 50,000)")
    if coverage["n_eval"] is not None:
        parts.append(f"eval {coverage['n_eval']:,} rows")
    return f"{head}: " + "; ".join(parts) + "."


def _missing_curve_message(label: str, model: str, train_treebank: str, eval_treebank: str) -> str:
    """Informative message for a curve whose configuration has no probing rows."""
    path = probing_result_path(
        model, train_treebank, PROBE_DEFAULTS["probe"], PROBE_DEFAULTS["init"], PROBE_DEFAULTS["pooling"]
    )
    return (
        f"No {label} curve: no rows for model `{model}`, train `{train_treebank}`, eval `{eval_treebank}` "
        f"(linear, pretrained, first). Expected in `{path.relative_to(ROOT).as_posix()}`."
    )


def _eval_set_reversals(delta: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Pairs whose Delta CoG changes sign between the own test sets and PUD.

    Parameters
    ----------
    delta
        Delta CoG table, either per run (``delta_cog``) or aggregated over seeds (``delta_cog_mean``).

    Returns
    -------
    ``{pair: (delta_own_test, delta_pud)}`` for every pair with opposite non-zero signs.
    """
    column = "delta_cog_mean" if "delta_cog_mean" in delta.columns else "delta_cog"
    if not {"pair", "eval_set", column} <= set(delta.columns):
        return {}
    wide = delta.pivot_table(index="pair", columns="eval_set", values=column, aggfunc="mean")
    if not {"own_test", "pud"} <= set(wide.columns):
        return {}
    out: dict[str, tuple[float, float]] = {}
    for pair, row in wide.iterrows():
        own, pud = float(row["own_test"]), float(row["pud"])
        if own * pud < 0:
            out[str(pair)] = (own, pud)
    return out


def _first_available_pair(curves: pd.DataFrame) -> int:
    """Index in PAIR_IDS of the first pair with at least one English or Italian selectivity curve (0 if none)."""
    if curves.empty or "model" not in curves.columns:
        return 0
    models = set(curves["model"])
    for index, spec in enumerate(PAIRS):
        if spec.en_model in models or spec.it_model in models:
            return index
    return 0


DELTA_COLUMN_CONFIG: dict[str, tuple[str, str | None]] = {
    "pair": ("Pair", None),
    "kind": ("Kind", None),
    "eval_set": ("Eval set", None),
    "cog_norm_en": ("CoG_norm EN", "%.4f"),
    "cog_norm_it": ("CoG_norm IT", "%.4f"),
    "delta_cog": ("Delta CoG (IT - EN)", "%+.4f"),
    "cog_norm_en_mean": ("CoG_norm EN (mean)", "%.4f"),
    "cog_norm_it_mean": ("CoG_norm IT (mean)", "%.4f"),
    "delta_cog_mean": ("Delta CoG (IT - EN, mean)", "%+.4f"),
    "delta_cog_std": ("Std over seeds", "%.4f"),
    "n_seeds": ("Seeds", None),
}
"""Display label and number format of each Delta CoG column (applied by the page with st.column_config)."""


def _readable_delta_view(view: pd.DataFrame) -> pd.DataFrame:
    """Delta CoG view with display names for pairs, kinds and evaluation sets (numbers unchanged)."""
    readable = view.copy()
    if "pair" in readable.columns:
        readable["pair"] = readable["pair"].map(_pair_display_name)
    if "eval_set" in readable.columns:
        readable["eval_set"] = readable["eval_set"].map(lambda key: EVAL_SETS.get(key, key))
    if "kind" in readable.columns:
        readable["kind"] = readable["kind"].map(lambda kind: {"paired": "two models"}.get(kind, kind))
    for column in ("cog_norm_en_mean", "cog_norm_it_mean", "delta_cog_mean", "delta_cog_std"):
        if column in readable.columns:
            # None (single seed) -> NaN, shown as an empty cell instead of the text "None".
            readable[column] = pd.to_numeric(readable[column], errors="coerce")
    return readable


def _pair_display_name(pair: str) -> str:
    try:
        spec = _pair_spec(pair)
    except (KeyError, ValueError):
        return pair
    if spec.kind == "paired":
        english = model_label(spec.en_model).split(" (")[0]
        italian = model_label(spec.it_model).split(" (")[0]
        if italian.startswith(english):
            return f"{english} (EN / IT)"
        return f"{english} / {italian}"
    return model_label(spec.en_model).split(" (")[0]
