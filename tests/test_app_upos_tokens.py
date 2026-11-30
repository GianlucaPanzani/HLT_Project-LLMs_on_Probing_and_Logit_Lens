"""Tests for the mGPT UPOS and Tokens page and its helpers (synthetic lens files, no model)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
PAGE = APP_DIR / "pages" / "08_mGPT_UPOS_and_Tokens.py"
for path in (ROOT / "src", APP_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tabs import upos_tokens  # noqa: E402
from tabs.upos_tokens import CurveSource, stabilization, summary_table, upos_tokens_takeaway  # noqa: E402


def _lens_frame(
    num_layers: int, upos_shift: float, n_positions: int = 800, lenses: tuple[str, ...] = ("logit", "tuned")
) -> pd.DataFrame:
    """Logit/tuned rows; UPOS rises ``upos_shift`` of the depth earlier than the token curve."""
    layers = np.arange(num_layers + 1)
    tau = layers / num_layers
    token = 0.4 / (1 + np.exp(-12 * (tau - 0.8)))
    upos = 0.7 / (1 + np.exp(-12 * (tau - 0.8 + upos_shift)))
    rows = []
    for lens in lenses:
        for layer in layers:
            rows.append(
                {
                    "model": "m", "dataset": "d", "lens": lens, "layer": int(layer), "L": num_layers,
                    "tau": float(tau[layer]), "top1_acc": float(token[layer]), "upos_top1_acc": float(upos[layer]),
                    "entropy_mean": 1.0, "kl_mean": 0.5, "n_positions": n_positions,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def lens_dir(tmp_path, monkeypatch):
    def fake_path(model: str, dataset: str, per_token: bool = False) -> Path:
        return tmp_path / f"{model}__{dataset}.parquet"

    monkeypatch.setattr(upos_tokens, "lens_result_path", fake_path)
    return tmp_path


def test_stabilization_and_summary(lens_dir):
    _lens_frame(24, 0.3).to_parquet(lens_dir / "mgpt__pud_en.parquet")
    source = CurveSource("mgpt", "pud_en")
    curve = upos_tokens.load_lens_curve(source)
    assert len(curve) == 25 and curve["layer"].tolist() == list(range(25))
    summary = summary_table({source: curve})
    row = summary.iloc[0]
    assert row["curve"] == "mGPT · EN"
    assert row["upos_layer"] < row["token_layer"]
    assert row["gap_tau"] > 0
    text = upos_tokens_takeaway(summary)
    assert "English" in text and "word category reaches 90% of its peak first" in text
    assert stabilization(np.zeros(5)) == (None, 0.0)


def test_missing_file_returns_none(lens_dir):
    assert upos_tokens.load_lens_curve(CurveSource("mgpt", "pud_it")) is None


def test_bad_file_raises(lens_dir):
    _lens_frame(24, 0.3).drop(columns=["upos_top1_acc"]).to_parquet(lens_dir / "mgpt__pud_en.parquet")
    with pytest.raises(ValueError, match="upos_top1_acc"):
        upos_tokens.load_lens_curve(CurveSource("mgpt", "pud_en"))


def _run_page(lens_dir, monkeypatch):
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(str(PAGE), default_timeout=30)
    page.run()
    return page


def test_page_without_results_shows_info(lens_dir, monkeypatch):
    page = _run_page(lens_dir, monkeypatch)
    assert not page.exception
    assert any("No mGPT lens results" in info.value for info in page.info)


def test_page_with_both_languages_and_reference(lens_dir, monkeypatch):
    _lens_frame(24, 0.3).to_parquet(lens_dir / "mgpt__pud_en.parquet")
    _lens_frame(24, 0.1).to_parquet(lens_dir / "mgpt__pud_it.parquet")
    _lens_frame(12, 0.2, 5000).to_parquet(lens_dir / "gpt2__pud_en.parquet")
    page = _run_page(lens_dir, monkeypatch)
    assert not page.exception
    assert len(page.success) == 1 and "Italian" in page.success[0].value
    assert len(page.dataframe) == 1 and len(page.dataframe[0].value) == 2

    page.checkbox(key="upos_tokens_monolingual").check().run()
    assert not page.exception
    assert len(page.dataframe[0].value) == 3
    assert any("GePpeTto" in info.value for info in page.info)


def test_tuned_only_mgpt_uses_tuned_lens_everywhere(lens_dir, monkeypatch):
    _lens_frame(24, 0.3, lenses=("tuned",)).to_parquet(lens_dir / "mgpt__pud_en.parquet")
    _lens_frame(24, 0.1, lenses=("tuned",)).to_parquet(lens_dir / "mgpt__pud_it.parquet")
    _lens_frame(12, 0.2, 5000, lenses=("logit", "tuned", "jacobian")).to_parquet(lens_dir / "gpt2__pud_en.parquet")
    curve = upos_tokens.load_lens_curve(CurveSource("mgpt", "pud_en"))
    assert set(curve["lens"]) == {"tuned"}
    with pytest.raises(ValueError, match="no 'logit' rows"):
        upos_tokens.load_lens_curve(CurveSource("mgpt", "pud_en"), lens="logit")

    page = _run_page(lens_dir, monkeypatch)
    assert not page.exception and not page.error
    assert any("tuned lens" in caption.value for caption in page.caption)
    page.checkbox(key="upos_tokens_monolingual").check().run()
    assert not page.exception and len(page.dataframe[0].value) == 3
