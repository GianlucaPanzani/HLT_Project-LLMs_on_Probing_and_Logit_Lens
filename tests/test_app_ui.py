"""Tests for the demo UI polish: home page, shared vocabulary, lens insights, partial Delta CoG."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
PAGES_DIR = APP_DIR / "pages"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from tabs import crossling, lens_insights, ui  # noqa: E402


def _summary_rows(rows):
    base = {"probe": "linear", "init": "pretrained", "pooling": "first", "task": "upos"}
    return pd.DataFrame([{**base, **row} for row in rows])


# ---------------------------------------------------------------- shared vocabulary


def test_every_finding_cites_an_existing_results_file():
    for finding in ui.FINDINGS:
        assert (ROOT / finding["source"]).is_file(), finding["source"]
        assert finding["page"] in {page for page, _ in ui.DEMO_ROUTE}


def test_every_registered_model_has_a_label_and_colour():
    from lib.registry import list_models
    from viz.palette import MODEL_COLORS

    for model in list_models():
        assert model in ui.MODEL_LABELS and model in MODEL_COLORS
    assert ui.model_label("unknown") == "unknown"


def test_cog_overview_keeps_own_treebank_linear_pretrained_rows():
    summary = _summary_rows([
        {"model": "gpt2", "train_treebank": "ewt", "eval_treebank": "ewt", "cog_norm": 0.59, "L": 12},
        {"model": "bert", "train_treebank": "ewt", "eval_treebank": "ewt", "cog_norm": 0.60, "L": 12},
        {"model": "bert", "train_treebank": "ewt", "eval_treebank": "pud_en", "cog_norm": 0.10, "L": 12},
        {"model": "bert", "train_treebank": "ewt", "eval_treebank": "ewt", "cog_norm": 0.90, "L": 12,
         "init": "random"},
        {"model": "bert_it", "train_treebank": "isdt", "eval_treebank": "isdt", "cog_norm": np.nan, "L": 12},
    ])
    overview = ui.cog_overview(summary)
    assert overview["model"].tolist() == ["gpt2", "bert"]
    assert overview["label"].tolist() == ["GPT-2 (EN)", "BERT-base (EN)"]
    assert len(ui.plot_cog_overview(overview).data) == 2
    assert ui.cog_overview(pd.DataFrame({"model": ["bert"]})).empty


# ---------------------------------------------------------------- lens insights


def test_commit_layers():
    top1 = [
        ["a", "x", "p"],  # layer 0
        ["b", "y", "q"],
        ["c", "y", "r"],
        ["c", "y", "r"],  # final layer 3
    ]
    assert lens_insights.commit_layers(top1) == [2, 1, 2]
    assert lens_insights.commit_layers([["a"], ["b"]]) == [1]
    assert lens_insights.commit_layers([["a"], ["a"]]) == [0]
    assert lens_insights.commit_layers([]) == []
    with pytest.raises(ValueError):
        lens_insights.commit_layers([["a", "b"], ["a"]])


def test_commit_summary_and_plot():
    summary = lens_insights.commit_summary([2, 12, 12, 6], 12)
    assert summary["mean_layer"] == 8 and summary["mean_tau"] == pytest.approx(8 / 12)
    assert summary["early_share"] == 0.5
    fig = lens_insights.plot_commit_layers(["a → b", "b → c"], [3, 12], [True, False], 12)
    assert list(fig.data[0].y) == [3, 12]


def test_examples_exist_for_both_lens_models():
    from tabs.lens_heatmap import MODELS

    for model in MODELS:
        assert len(lens_insights.EXAMPLES[model]) >= 3
        assert all(text.strip() for text in lens_insights.EXAMPLES[model].values())


# ---------------------------------------------------------------- partial Delta CoG


def test_partial_delta_keeps_complete_pairs_only():
    summary = _summary_rows([
        {"model": "bert", "train_treebank": "ewt", "eval_treebank": tb, "cog_norm": 0.60, "L": 12}
        for tb in ("ewt", "pud_en")
    ] + [
        {"model": "bert_it", "train_treebank": "isdt", "eval_treebank": tb, "cog_norm": 0.62, "L": 12}
        for tb in ("isdt", "pud_it")
    ] + [
        {"model": "gpt2", "train_treebank": "ewt", "eval_treebank": "ewt", "cog_norm": 0.59, "L": 12},
    ])
    delta = crossling._partial_delta(summary)
    assert delta["pair"].tolist() == ["bert", "bert"]
    assert delta["delta_cog"].round(4).tolist() == [0.02, 0.02]
    assert crossling._partial_delta(summary.iloc[:0]) is None


# ---------------------------------------------------------------- pages


def test_home_page_without_summary(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ui, "SUMMARY_PATH", tmp_path / "missing.parquet")
    page = AppTest.from_file(str(PAGES_DIR / "00_Home.py"), default_timeout=30)
    page.run()
    assert not page.exception
    assert page.title[0].value == "Inside a Language Model"
    assert len(page.info) == 1 and "cog.parquet" in page.info[0].value
    assert len(page.get("plotly_chart")) == 0
    assert len(page.subheader) == 3


def test_home_page_with_summary_and_no_torch(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    path = tmp_path / "cog.parquet"
    _summary_rows([
        {"model": "bert", "train_treebank": "ewt", "eval_treebank": "ewt", "cog_norm": 0.60, "L": 12},
        {"model": "distilbert", "train_treebank": "ewt", "eval_treebank": "ewt", "cog_norm": 0.63, "L": 6},
    ]).to_parquet(path)
    monkeypatch.setattr(ui, "SUMMARY_PATH", path)
    torch_keys = [k for k in sys.modules if k == "torch" or k.startswith("torch.")]
    saved = {k: sys.modules.pop(k) for k in torch_keys}
    try:
        page = AppTest.from_file(str(PAGES_DIR / "00_Home.py"), default_timeout=30)
        page.run()
        assert not page.exception
        assert len(page.get("plotly_chart")) == 1 and len(page.info) == 0
        assert "torch" not in sys.modules
    finally:
        sys.modules.update(saved)


def _fake_grid(words, num_layers=12):
    tokens = ["<bos>", *words]
    nxt = [*words, "—"]
    top1 = [[f"w{layer}" for _ in tokens] for layer in range(num_layers + 1)]
    top1[-1] = list(nxt[:-1]) + ["."]
    for layer in range(8, num_layers):
        top1[layer][0] = top1[-1][0]
    ticks = [f"<b>{a}</b> → {b}" for a, b in zip(tokens, nxt, strict=True)]
    shape = (num_layers + 1, len(tokens))
    return ticks, tokens, nxt, top1, np.ones(shape), np.ones(shape), False


def test_lens_page_examples_and_commit_chart(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from tabs import lens_heatmap

    monkeypatch.setattr(lens_heatmap, "load_lens_params", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(lens_heatmap, "load_lens_model", lambda *_a, **_k: (None, None, {}))
    monkeypatch.setattr(lens_heatmap, "compute_lens_grid", lambda _m, _t, words, *_a: _fake_grid(words))

    page = AppTest.from_file(str(PAGES_DIR / "01_Lens_Heatmap.py"), default_timeout=30)
    page.run()
    assert not page.exception
    assert len(page.get("plotly_chart")) == 2
    assert any("locks in at layer" in c.value for c in page.caption)

    example = next(iter(lens_insights.EXAMPLES["gpt2"]))
    page.selectbox(key="lens_example_gpt2").set_value(example).run()
    assert not page.exception
    assert page.text_area(key="lens_text_gpt2").value == lens_insights.EXAMPLES["gpt2"][example]


def test_cog_overview_names_language_for_multilingual_models():
    import pandas as pd
    from tabs.ui import cog_overview

    base = {"probe": "linear", "init": "pretrained", "pooling": "first", "task": "upos", "L": 12}
    summary = pd.DataFrame([
        {**base, "model": "mbert", "train_treebank": "ewt", "eval_treebank": "ewt", "cog_norm": 0.609},
        {**base, "model": "mbert", "train_treebank": "isdt", "eval_treebank": "isdt", "cog_norm": 0.601},
        {**base, "model": "bert", "train_treebank": "ewt", "eval_treebank": "ewt", "cog_norm": 0.598},
    ])
    labels = cog_overview(summary)["label"].tolist()
    assert labels == ["BERT-base (EN)", "mBERT on ISDT (IT)", "mBERT on EWT (EN)"]


def test_compact_mapping_table_flags_matches():
    import pandas as pd
    from tabs.cka import _compact_mapping_table

    raw = pd.DataFrame({
        "distilbert_layer": [0, 1], "rigid_bert_layer": [0, 2], "cka_best_bert_layer": [0, 1],
        "cka_best_cka": [0.95, 0.88], "distilbert_sel": [0.11, 0.21],
        "rigid_sel_diff": [0.0, -0.02], "cka_best_sel_diff": [0.0, 0.03], "extra": [1, 2],
    })
    compact = _compact_mapping_table(raw)
    assert compact["match"].tolist() == ["✓", "off by 1"]
    assert "extra" not in compact.columns


def test_takeaways_from_data():
    import pandas as pd
    import plotly.graph_objects as go
    from tabs.takeaways import (
        compression_takeaway,
        crossling_takeaway,
        lens_takeaway,
        probe_comparison_takeaway,
        probing_takeaway,
    )

    lens = lens_takeaway("gpt2", 2, 7, {"mean_layer": 11.4, "mean_tau": 0.95, "early_share": 0.12}, 12)
    assert "2/7" in lens and "11.4 of 12" in lens and "late" in lens
    assert lens_takeaway("gpt2", 0, 0, {"mean_layer": 11.0, "mean_tau": 0.9}, 12) is None

    figure = go.Figure([
        go.Scatter(y=[0.1, 0.3, 0.2], name="BERT-base (EN) · pretrained"),
        go.Scatter(y=[0.0, 0.01, 0.02], name="BERT-base (EN) · random"),
    ])
    text = probing_takeaway(figure, "Selectivity", "selectivity")
    assert "layer 1 of 2 for BERT-base" in text and "0.02" in text

    mapping = pd.DataFrame({"distilbert_layer": [0, 1, 2], "rigid_bert_layer": [0, 2, 4],
                            "cka_best_bert_layer": [0, 1, 4]})
    text = compression_takeaway(mapping, 0.598, 0.626, 0.382, 0.337)
    assert "2 of 3" in text and "layer 1 best matches a BERT layer one layer away" in text and "deeper" in text

    delta = pd.DataFrame({"pair": ["mbert", "mbert"], "eval_set": ["own_test", "pud"],
                          "delta_cog_mean": [-0.0076, 0.0066]})
    assert "flips" in crossling_takeaway(delta, "mbert", "mBERT")
    assert crossling_takeaway(delta, "gpt2", "GPT-2") is None

    comparison = pd.DataFrame({"model": ["bert", "bert"], "mlp_acc": [0.9, 0.958], "linear_acc": [0.9, 0.952],
                               "delta_selectivity_pp": [-1.0, -2.0]})
    text = probe_comparison_takeaway(comparison)
    assert "+0.60 pp (BERT-base)" in text and "every layer" in text
