"""Helpers for Page 03: CKA and compression explorer (issue A3/A5, owner Filippo).

Provides cached parquet loading, filename parsing, and table formatting helpers.
UI composition lives in app/pages/03_Compression.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st

from lib.paths import cka_result_path, probing_result_path

CKA_DIR: Path = cka_result_path("bert", "distilbert", "ewt").parent
PROBING_DIR: Path = probing_result_path("bert", "ewt", "linear", "pretrained", "first").parent


@st.cache_data(show_spinner=False, max_entries=64)
def _read_parquet_cached(path_str: str, modified_ns: int, size: int) -> pd.DataFrame:
    """Read parquet file cached on file modification timestamp and size.

    Parameters
    ----------
    path_str : str
        String path to the parquet file.
    modified_ns : int
        File modification time in nanoseconds.
    size : int
        File size in bytes.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    return pd.read_parquet(path_str)


def _load_parquet(path: Path) -> pd.DataFrame:
    """Load a parquet file with stat-based caching.

    Parameters
    ----------
    path : Path
        Path to the parquet file.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    stat = path.stat()
    return _read_parquet_cached(str(path), stat.st_mtime_ns, stat.st_size)


def _parse_cka_filename(path: Path) -> tuple[str, str, str]:
    """Parse model_a, model_b, and treebank from CKA filename.

    CONTRACTS.md §8: ``results/cka/{model_a}__vs__{model_b}__{treebank}.parquet``.

    Parameters
    ----------
    path : Path
        Parquet file path.

    Returns
    -------
    tuple[str, str, str]
        (model_a, model_b, treebank)
    """
    stem = path.stem
    match = re.match(r"^([a-zA-Z0-9_-]+)__vs__([a-zA-Z0-9_-]+)__([a-zA-Z0-9_-]+)$", stem)
    if match:
        return match.group(1), match.group(2), match.group(3)
    return "bert", "distilbert", "ewt"


def _format_mapping_table(df: pd.DataFrame) -> pd.DataFrame:
    """Format numeric columns of the layer mapping table for clean display.

    Parameters
    ----------
    df : pd.DataFrame
        Raw mapping table from ``build_layer_mapping_table``.

    Returns
    -------
    pd.DataFrame
        Formatted DataFrame with rounded float values.
    """
    formatted = df.copy()
    float_cols = [
        "distilbert_acc", "distilbert_sel",
        "rigid_bert_acc", "rigid_bert_sel", "rigid_acc_diff", "rigid_sel_diff",
        "cka_best_bert_acc", "cka_best_bert_sel", "cka_best_cka",
        "cka_best_acc_diff", "cka_best_sel_diff",
    ]
    for col in float_cols:
        if col in formatted.columns:
            formatted[col] = formatted[col].map(
                lambda v: f"{v:+.4f}" if "diff" in col else f"{v:.4f}"
            )
    return formatted


MAPPING_COLUMNS = {
    "distilbert_layer": "DistilBERT layer",
    "rigid_bert_layer": "BERT layer (1:2)",
    "cka_best_bert_layer": "BERT layer (CKA-best)",
    "match": "Same?",
    "cka_best_cka": "CKA",
    "distilbert_sel": "DistilBERT selectivity",
    "rigid_sel_diff": "Δ selectivity vs 1:2",
    "cka_best_sel_diff": "Δ selectivity vs CKA-best",
}


def _compact_mapping_table(df: pd.DataFrame) -> pd.DataFrame:
    """Demo-sized view of the mapping table: layers, match flag, CKA and selectivity deltas.

    Parameters
    ----------
    df : pd.DataFrame
        Raw mapping table from ``build_layer_mapping_table``.

    Returns
    -------
    pd.DataFrame
        The columns of ``MAPPING_COLUMNS`` that exist, plus ``match`` ("✓" when both mappings agree).
    """
    compact = df.copy()
    if {"rigid_bert_layer", "cka_best_bert_layer"} <= set(compact.columns):
        same = compact["rigid_bert_layer"].eq(compact["cka_best_bert_layer"])
        compact["match"] = same.map({True: "✓", False: "off by "}) + (
            (compact["cka_best_bert_layer"] - compact["rigid_bert_layer"]).abs().round().astype(int).astype(str).where(~same, "")
        )
    return compact[[column for column in MAPPING_COLUMNS if column in compact.columns]]


MAPPING_COLUMN_CONFIG = {
    "distilbert_layer": st.column_config.NumberColumn(MAPPING_COLUMNS["distilbert_layer"], format="%d"),
    "rigid_bert_layer": st.column_config.NumberColumn(MAPPING_COLUMNS["rigid_bert_layer"], format="%d"),
    "cka_best_bert_layer": st.column_config.NumberColumn(MAPPING_COLUMNS["cka_best_bert_layer"], format="%d"),
    "match": st.column_config.TextColumn(MAPPING_COLUMNS["match"]),
    "cka_best_cka": st.column_config.NumberColumn(MAPPING_COLUMNS["cka_best_cka"], format="%.3f"),
    "distilbert_sel": st.column_config.NumberColumn(MAPPING_COLUMNS["distilbert_sel"], format="%.3f"),
    "rigid_sel_diff": st.column_config.NumberColumn(MAPPING_COLUMNS["rigid_sel_diff"], format="%+.3f"),
    "cka_best_sel_diff": st.column_config.NumberColumn(MAPPING_COLUMNS["cka_best_sel_diff"], format="%+.3f"),
}
