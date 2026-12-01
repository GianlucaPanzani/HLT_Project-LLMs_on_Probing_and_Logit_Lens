"""Tests for app Tab 4 cross-linguistic helpers (issue A4)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from tabs import crossling  # noqa: E402, I001


def test_eval_treebanks_own_and_pud():
    spec = crossling._pair_spec("gpt2")
    en, it = crossling._eval_treebanks(spec, "own_test")
    assert en == "ewt" and it == "isdt"
    en, it = crossling._eval_treebanks(spec, "pud")
    assert en == "pud_en" and it == "pud_it"


def test_format_delta_table_rounds():
    delta = pd.DataFrame(
        {
            "pair": ["gpt2"],
            "kind": ["paired"],
            "eval_set": ["own_test"],
            "cog_norm_en": [0.123456],
            "cog_norm_it": [0.234567],
            "delta_cog": [0.111111],
        }
    )
    view = crossling._format_delta_table(delta)
    assert view.iloc[0]["delta_cog"] == 0.1111


def test_crossling_page_missing_results_does_not_crash(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(crossling, "_load_probing_results", lambda: None)
    page = AppTest.from_file(str(APP_DIR / "pages" / "04_Crossling.py"))
    page.run()
    assert not page.exception
    assert len(page.info) == 1
    assert "No probing results found" in page.info[0].value

# ---------------------------------------------------------------- A4 acceptance gaps (seeds, CoG, reversals, missing configs)

LANG = {"ewt": "en", "pud_en": "en", "isdt": "it", "pud_it": "it"}
KIND = {"bert": "encoder", "bert_it": "encoder", "mbert": "encoder", "gpt2": "decoder", "geppetto": "decoder", "mgpt": "decoder"}
LAYERS = {"mgpt": 24}


def _synthetic_results(*, drop_model: str | None = None, shift: dict[tuple[str, str], float] | None = None) -> pd.DataFrame:
    """Probing rows for every pair, both eval sets and three seeds (mGPT: seed 42 only).

    ``shift`` moves the selectivity peak of one (model, eval_treebank) curve deeper, to create known Delta CoG signs.
    """
    import numpy as np

    shift = shift or {}
    configs = [
        ("mbert", "ewt", ("ewt", "pud_en")), ("mbert", "isdt", ("isdt", "pud_it")),
        ("mgpt", "ewt", ("ewt", "pud_en")), ("mgpt", "isdt", ("isdt", "pud_it")),
        ("bert", "ewt", ("ewt", "pud_en")), ("bert_it", "isdt", ("isdt", "pud_it")),
        ("gpt2", "ewt", ("ewt", "pud_en")), ("geppetto", "isdt", ("isdt", "pud_it")),
    ]
    rows = []
    for model, train, evals in configs:
        if model == drop_model:
            continue
        num_layers = LAYERS.get(model, 12)
        seeds = (42,) if model == "mgpt" else (42, 43, 44)
        for eval_tb in evals:
            peak = 0.5 + shift.get((model, eval_tb), 0.0)
            for seed in seeds:
                for layer in range(num_layers + 1):
                    tau = layer / num_layers
                    upos = 0.6 + 0.35 * np.exp(-((tau - peak) ** 2) / 0.05) + 0.001 * (seed - 42)
                    for task, acc in (("upos", upos), ("control", 0.55)):
                        rows.append({
                            "model": model, "train_treebank": train, "eval_treebank": eval_tb,
                            "lang": LANG[eval_tb], "kind": KIND[model], "probe": "linear", "task": task,
                            "init": "pretrained", "pooling": "first", "layer": layer, "L": num_layers, "tau": tau,
                            "acc": float(acc), "n_train": 49_986 if model == "mgpt" else 50_000,
                            "n_eval": 25_094 if eval_tb == "ewt" else 21_180, "hparams": "{}", "seed": seed,
                        })
    return pd.DataFrame(rows)


def _delta_for(results: pd.DataFrame) -> pd.DataFrame:
    from ws3_crossling.delta_cog import aggregate_delta_cog, delta_cog_by_seed

    return aggregate_delta_cog(delta_cog_by_seed(results))


# IT deeper on PUD, EN deeper on own test: the evaluation-set reversal described in X5.
REVERSAL = {("gpt2", "ewt"): 0.1, ("geppetto", "pud_it"): 0.1}


def test_seed_coverage_and_caption():
    results = _synthetic_results()
    cov = crossling._seed_coverage(results, model="bert", train_treebank="ewt", eval_treebank="pud_en")
    assert cov["seeds"] == [42, 43, 44] and cov["n_seeds"] == 3
    assert cov["n_train_min"] == cov["n_train_max"] == 50_000 and cov["n_eval"] == 21_180
    caption = crossling._coverage_caption("EN", "bert", "ewt", "pud_en", cov)
    assert "seeds 42, 43, 44 (mean over 3)" in caption and "50,000" in caption and "21,180" in caption

    single = crossling._seed_coverage(results, model="mgpt", train_treebank="isdt", eval_treebank="isdt")
    assert single["seeds"] == [42]
    assert "single seed" in crossling._coverage_caption("IT", "mgpt", "isdt", "isdt", single)
    assert crossling._seed_coverage(results, model="bert", train_treebank="isdt", eval_treebank="isdt") == {}


def test_missing_curve_message_names_the_configuration():
    message = crossling._missing_curve_message("IT", "geppetto", "isdt", "pud_it")
    assert "geppetto" in message and "pud_it" in message
    assert "results/probing/geppetto__isdt__linear__pretrained__first.parquet" in message


def test_eval_set_reversals_from_aggregated_and_single_tables():
    delta = _delta_for(_synthetic_results(shift=REVERSAL))
    reversals = crossling._eval_set_reversals(delta)
    assert set(reversals) == {"gpt2"}
    own, pud = reversals["gpt2"]
    assert own < 0 < pud

    single = pd.DataFrame({"pair": ["bert", "bert"], "eval_set": ["own_test", "pud"], "delta_cog": [0.01, 0.02]})
    assert crossling._eval_set_reversals(single) == {}
    assert crossling._eval_set_reversals(pd.DataFrame({"pair": ["bert"]})) == {}


def test_cog_description_is_weighted_mean_not_peak():
    text = crossling.COG_DESCRIPTION.lower()
    assert "weighted mean" in text and "not the depth of its peak" in text


def _run_page(monkeypatch, results: pd.DataFrame, delta: pd.DataFrame | None):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(crossling, "_load_probing_results", lambda: results)
    monkeypatch.setattr(crossling, "_load_delta_table", lambda: delta)
    page = AppTest.from_file(str(APP_DIR / "pages" / "04_Crossling.py"), default_timeout=60)
    page.run()
    assert not page.exception
    return page


def test_page_with_all_pairs_and_eval_modes(monkeypatch):
    results = _synthetic_results(shift=REVERSAL)
    page = _run_page(monkeypatch, results, _delta_for(results))

    pair, eval_set, metric = page.selectbox
    assert list(pair.options) == [
        "mBERT on EN and IT",
        "mGPT on EN and IT",
        "BERT-base (EN) vs BERT-base Italian (IT)",
        "GPT-2 (EN) vs GePpeTto (IT)",
    ]
    assert list(eval_set.options) == ["Own test (EWT / ISDT)", "PUD (EN / IT)"]
    assert len(metric.options) == 3

    for pair_id in ("mbert", "mgpt", "bert", "gpt2"):
        for eval_key in ("own_test", "pud"):
            page.selectbox(key="crossling_pair").set_value(pair_id)
            page.selectbox(key="crossling_eval").set_value(eval_key)
            page.run()
            assert not page.exception
            captions = " ".join(c.value for c in page.caption)
            assert "EN:" in captions and "IT:" in captions and "weighted mean" in captions
            expected = "single seed" if pair_id == "mgpt" else "mean over 3"
            assert expected in captions
            reversal_shown = any("flips between the own test sets" in s.value for s in page.success)
            assert reversal_shown == (pair_id == "gpt2")


def test_page_reports_a_missing_side(monkeypatch):
    results = _synthetic_results(drop_model="geppetto")
    page = _run_page(monkeypatch, results, _delta_for(_synthetic_results()))
    page.selectbox(key="crossling_pair").set_value("gpt2")
    page.run()
    assert not page.exception
    assert any("No IT curve" in i.value and "geppetto" in i.value for i in page.info)
    assert any("EN:" in c.value for c in page.caption)


def test_page_missing_delta_table(monkeypatch):
    page = _run_page(monkeypatch, _synthetic_results(), None)
    assert any("Missing Delta CoG summary" in i.value for i in page.info)


def test_first_available_pair_skips_pairs_without_data():
    curves = crossling.selectivity_curves(_synthetic_results(drop_model="mbert").query("model != 'mgpt'"))
    assert crossling.PAIR_IDS[crossling._first_available_pair(curves)] == "bert"
    assert crossling._first_available_pair(curves.iloc[:0]) == 0
