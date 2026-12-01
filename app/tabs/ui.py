"""Shared demo vocabulary: display names, colours, page guides and headline findings.

No Streamlit calls here: pages import these constants and helpers and render them themselves.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from lib.paths import ROOT
from viz.palette import MODEL_COLORS

MODEL_LABELS: dict[str, str] = {
    "bert": "BERT-base (EN)",
    "distilbert": "DistilBERT (EN)",
    "gpt2": "GPT-2 (EN)",
    "bert_it": "BERT-base Italian (IT)",
    "geppetto": "GePpeTto (IT)",
    "mbert": "mBERT (multilingual)",
    "mgpt": "mGPT (multilingual)",
}


TREEBANK_LABELS: dict[str, str] = {
    "ewt": "EWT (EN)",
    "pud_en": "PUD (EN)",
    "isdt": "ISDT (IT)",
    "pud_it": "PUD (IT)",
}

GLOSSARY: dict[str, str] = {
    "UPOS": "Universal part-of-speech tag of a word (NOUN, VERB, DET, ...), 17 classes from Universal Dependencies.",
    "Probe": "A small classifier trained on frozen hidden states of one layer to predict UPOS. "
    "High accuracy means the information is easy to read out at that layer.",
    "Control task": "Each word type gets a random but fixed label (Hewitt and Liang, 2019). "
    "A probe can only solve it by memorising words.",
    "Selectivity": "UPOS accuracy minus control accuracy at the same layer: how much of the probe's success "
    "is not memorisation.",
    "Relative depth (tau)": "Layer divided by the number of layers, so models with 6, 12 or 24 layers share one axis.",
    "CoG_norm": "Centre of gravity of the selectivity curve: the selectivity-weighted mean relative depth. "
    "It says where the information sits on average, not where the peak is.",
    "Logit lens": "Decode an intermediate hidden state with the model's own final layer norm and output matrix, "
    "as if the network stopped at that layer.",
    "Tuned / Jacobian lens": "Variants that first map the intermediate state closer to the final layer "
    "(learned affine map / training-free linearisation) before decoding.",
    "CKA": "Centered Kernel Alignment: similarity (0-1) between the representations of two layers, "
    "invariant to rotation and scale, so layers of different models can be compared.",
}

PAGE_GUIDES: dict[str, str] = {
    "upos_tokens": (
        "- A **lens** reads each layer as if it were the last one and takes its top-1 next-token guess. The mGPT run "
        "uses the **tuned lens** (a small translator trained per layer), so the reference models use it too.\n"
        "- **Exact token** (solid): the guess is the true next token.\n"
        "- **Word category** (dashed): the guess is mapped to a part of speech with a lexicon built on the training "
        "treebank (EWT for English, ISDT for Italian) and compared with the next word's gold UPOS.\n"
        "- If the dashed curve climbs earlier than the solid one, the model knows *what kind* of word comes next "
        "before it knows *which* word.\n"
        "- The table marks the first layer where each curve reaches 90% of its own peak."
    ),
    "lens": (
        "- Each **row** is a layer (0 = input embeddings, top = final layer), each **column** a position in "
        "the sentence: the model reads the word on the left of the arrow and must predict the word on the right.\n"
        "- Each **cell** shows the word that layer would predict if the network stopped there; "
        "**✓** marks a correct guess.\n"
        "- **Colour**: entropy = how uncertain that layer is; KL = how far its prediction is from the final one.\n"
        "- **Lens**: logit decodes directly; tuned and Jacobian first translate the layer into the final layer's "
        "space, so their early rows are usually more meaningful."
    ),
    "probing": (
        "- For each layer, a linear classifier was trained on frozen hidden states to predict the UPOS tag "
        "of each word; the curve shows how well it works, layer by layer.\n"
        "- **Selectivity** (task minus control accuracy) is the fair metric: it removes what a probe could "
        "get by memorising words.\n"
        "- **Dashed** curves use the same architecture with random weights: the gap to the solid curve is what "
        "pretraining adds.\n"
        "- The x axis can be the **relative depth** (layer / L), so models of different depth are comparable."
    ),
    "compression": (
        "- **DistilBERT** (6 layers) was distilled from **BERT** (12 layers) and initialised from every second "
        "BERT layer, so the natural guess is DistilBERT layer *l* ≈ BERT layer *2l*.\n"
        "- The **CKA heatmap** shows how similar each pair of layers really is (brighter = more similar); "
        "the marked diagonal is the 1:2 guess.\n"
        "- The **table and selectivity plot** check whether matched layers also carry the same grammatical "
        "information."
    ),
    "crossling": (
        "- Same probing experiment, run on **English** and **Italian**: either one multilingual model on both "
        "languages, or an English and an Italian model of the same architecture.\n"
        "- The x axis is relative depth; the dashed lines mark each curve's centre of gravity (CoG_norm).\n"
        "- **Delta CoG** = Italian minus English: positive means grammar sits slightly deeper in Italian.\n"
        "- **Own test** uses each language's own treebank; **PUD** uses the same 1,000 sentences translated, "
        "which is the fairer comparison."
    ),
    "linear_vs_mlp": (
        "- Same layers, two probes: a **linear** one and a small **MLP** (one hidden layer).\n"
        "- If the MLP only raised **UPOS** accuracy, it would find extra structure; if it also raises **control** "
        "accuracy, it is memorising.\n"
        "- The **selectivity** panel answers the question: a lower MLP curve means its extra capacity goes "
        "into memorisation."
    ),
}

# Headline findings for the home page. Every number is copied from the cited results file.
FINDINGS: tuple[dict[str, str], ...] = (
    {
        "title": "Grammar becomes most selective late",
        "page": "Probing",
        "text": "Linear-probe selectivity for the current word's UPOS peaks at layer 11 in BERT and 12 in GPT-2; "
        "their centres of gravity are almost identical (CoG_norm 0.598 vs 0.594).",
        "source": "docs/results/ws1_probing.md",
    },
    {
        "title": "Seeing the next word matters",
        "page": "Probing",
        "text": "The next word's UPOS is decodable from BERT with 83.0% accuracy (it can attend to that word) "
        "but only 52.7% from GPT-2, which must predict it.",
        "source": "docs/results/ws1_probing.md",
    },
    {
        "title": "A bigger probe memorises more",
        "page": "Linear vs MLP",
        "text": "The MLP adds only +0.6 pp (BERT) and +0.4 pp (GPT-2) to the best UPOS accuracy, but its selectivity "
        "is lower than the linear probe's at every layer.",
        "source": "docs/results/ws1_probing.md",
    },
    {
        "title": "DistilBERT roughly keeps the 1:2 map",
        "page": "Compression",
        "text": "The most CKA-similar BERT layer equals the 1:2 guess for DistilBERT layers 0, 2, 4 and 6 and is "
        "one layer off for 1, 3 and 5; DistilBERT's CoG_norm is slightly deeper (0.626 vs 0.598).",
        "source": "docs/results/ws2_compression.md",
    },
    {
        "title": "No clear English vs Italian depth shift",
        "page": "Crossling",
        "text": "Delta CoG stays within about ±0.02, and for three of the four model pairs its sign flips between the "
        "own test sets and the parallel PUD sentences: Italian grammar does not consistently sit deeper.",
        "source": "docs/results/ws3_crossling.md",
    },
    {
        "title": "Category before word",
        "page": "Lens Heatmap",
        "text": "In GPT-2 the next word's UPOS is linearly decodable by layer 5 (90% of its peak), while the logit "
        "lens only commits to the exact next token at layer 12.",
        "source": "docs/results/ws4_lens.md",
    },
)

DEMO_ROUTE: tuple[tuple[str, str], ...] = (
    ("Lens Heatmap", "Watch GPT-2 build its prediction layer by layer on a sentence of your choice."),
    ("Probing", "Where in BERT and GPT-2 is part of speech easiest to read out, and how much is memorisation?"),
    ("Linear vs MLP", "Does a more powerful probe find more grammar, or just memorise more?"),
    ("Compression", "Does a distilled 6-layer model keep the teacher's layer hierarchy?"),
    ("Crossling", "Does grammar sit at a different depth in Italian than in English?"),
    ("mGPT UPOS and Tokens", "Does a multilingual GPT settle the kind of next word before the word itself, in both languages?"),
)

SUMMARY_PATH: Path = ROOT / "results" / "summary" / "cog.parquet"


def model_label(model: str) -> str:
    """Display name of a registry model key (the key itself if unknown)."""
    return MODEL_LABELS.get(model, model)


def cog_overview(summary: pd.DataFrame) -> pd.DataFrame:
    """One CoG_norm per model for the home-page overview.

    Parameters
    ----------
    summary
        ``results/summary/cog.parquet`` (CONTRACTS.md section 7).

    Returns
    -------
    Columns ``model``, ``label``, ``cog_norm``, ``eval_treebank``, ``L`` for linear, pretrained, first-pooling,
    current-word UPOS probes evaluated on their own training treebank, sorted by CoG_norm. Empty if none match.
    """
    needed = {"model", "train_treebank", "eval_treebank", "probe", "init", "pooling", "task", "cog_norm", "L"}
    if not needed <= set(summary.columns):
        return pd.DataFrame(columns=["model", "label", "cog_norm", "eval_treebank", "L"])
    mask = (
        summary["probe"].eq("linear")
        & summary["init"].eq("pretrained")
        & summary["pooling"].eq("first")
        & summary["task"].eq("upos")
        & summary["train_treebank"].eq(summary["eval_treebank"])
        & summary["cog_norm"].notna()
    )
    rows = summary.loc[mask, ["model", "cog_norm", "eval_treebank", "L"]]
    rows = rows.groupby(["model", "eval_treebank"], as_index=False).agg(cog_norm=("cog_norm", "mean"), L=("L", "first"))
    rows["label"] = rows["model"].map(model_label)
    # A multilingual model has one row per language: name the language so the dots do not share a line.
    repeated = rows["model"].duplicated(keep=False)
    rows.loc[repeated, "label"] = rows.loc[repeated, "model"].map(model_label).str.replace(
        r" \(multilingual\)$", "", regex=True
    ) + " on " + rows.loc[repeated, "eval_treebank"].map(lambda tb: TREEBANK_LABELS.get(tb, tb))
    return rows.sort_values("cog_norm").reset_index(drop=True)[["model", "label", "cog_norm", "eval_treebank", "L"]]


def plot_cog_overview(overview: pd.DataFrame) -> go.Figure:
    """Dot plot of CoG_norm per model on the shared relative-depth axis."""
    fig = go.Figure()
    for row in overview.itertuples():
        fig.add_trace(
            go.Scatter(
                x=[row.cog_norm],
                y=[row.label],
                mode="markers+text",
                marker={"size": 16, "color": MODEL_COLORS.get(row.model, "#6b7280")},
                text=[f"{row.cog_norm:.3f}"],
                textposition="middle right",
                name=row.label,
                hovertemplate=f"{row.label}<br>CoG_norm %{{x:.4f}}<br>L = {int(row.L)} layers<extra></extra>",
                showlegend=False,
            )
        )
    fig.update_layout(
        height=90 + 48 * max(len(overview), 1),
        margin={"l": 10, "r": 30, "t": 10, "b": 40},
        xaxis={"range": [0, 1], "title": "Relative depth (0 = input, 1 = last layer)", "zeroline": False},
        yaxis={"title": None},
        plot_bgcolor="white",
    )
    return fig
