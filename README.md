<div align="center">

# Inside a Language Model: Probing and the Logit Lens

**Where do frozen Transformers store grammar, and when do they decide which word comes next?**

🏆 **Best Project Award** · Human Language Technologies poster session, University of Pisa (December 2026) · chosen among 12 teams

[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face Transformers](https://img.shields.io/badge/🤗-Transformers-FFD21E)](https://huggingface.co/docs/transformers)
[![Streamlit demo](https://img.shields.io/badge/demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](#interactive-demo)

[**📄 Report (PDF)**](report.pdf) · [**🖼️ Poster (PDF)**](poster.pdf) · [**▶️ Interactive demo**](#interactive-demo) · [**🔁 Reproduce**](#reproducing-the-results)

<a href="poster.pdf"><img src="docs/assets/poster_preview.png" alt="Project poster" width="560"></a>

</div>

---

## Overview

We look inside **seven frozen Transformer language models**, in **English and Italian**, layer by layer, with three families of tools:

- **Supervised probing with control tasks**: can a small classifier read each word's part of speech (UPOS) from a layer, beyond memorising word identities?
- **Linear CKA**: does a distilled 6-layer model keep the geometry of its 12-layer teacher?
- **Vocabulary-space lenses** (Logit, Tuned and Jacobian lens): what would the model predict next if it stopped at this layer?

No model is trained or fine-tuned: only small probes and lens translators are fitted on top of frozen representations.

## Key findings

| Question | Finding |
|---|---|
| **Where is part of speech encoded?** (BERT, GPT-2) | UPOS accuracy peaks in the middle layers (BERT 95.2% at layer 6, GPT-2 93.4% at layer 8), but **selectivity peaks near the top** (layers 11 and 12): control-task accuracy falls faster than task accuracy. Randomly initialised models stay near zero selectivity. |
| **Is a stronger probe better?** | An MLP probe adds only **+0.85 pp** UPOS accuracy but **+12–13 pp** on the random-label control task, so it is **less selective at all 13 layers**. |
| **Does distillation keep the layer hierarchy?** (BERT → DistilBERT) | Linear CKA follows a **near 1:2 layer map** (0.95 at the embeddings, 0.62 at the top). The best-matching BERT layer equals the 1:2 guess for 4 of 7 DistilBERT layers and is one layer off for the rest. UPOS accuracy stays within 0.5 pp (94.8% vs 95.2%) with slightly lower selectivity. |
| **Does Italian encode grammar at a different depth?** (mBERT, mGPT, BERT/BERT-it, GPT-2/GePpeTto) | The shift in selectivity depth is **tiny (\|ΔCoG\| < 0.02)** and **changes sign** between in-domain test sets and the parallel PUD sentences. |
| **Category before word?** (GPT-2, GePpeTto) | With the Tuned Lens, the **grammatical category of the next word stabilises 2–3 layers before the exact word** (GPT-2: layer 9 vs 11; GePpeTto: layer 7 vs 10). The uncalibrated Logit Lens misses this on Italian. |

Full numbers, baselines and limitations are in the [report](report.pdf).

<details>
<summary><b>Selected figures</b></summary>

<br>

**UPOS accuracy, control accuracy and selectivity by relative depth (BERT vs GPT-2)**
<img src="docs/results/figures/ws1/bert_vs_gpt2__ewt__ewt__seed42__upos_curves.png" alt="Probing curves" width="100%">

**Grammatical category vs exact token, three lenses (GPT-2)**
<img src="docs/results/figures/ws4/gpt2_overlay.png" alt="Lens overlay GPT-2" width="100%">

**English vs Italian: shift of selectivity depth (ΔCoG) per model pair**
<img src="docs/results/figures/ws3/delta_cog.png" alt="Delta CoG" width="70%">

</details>

## Models and data

| | |
|---|---|
| **English models** | `bert-base-cased`, `distilbert-base-cased`, `gpt2` |
| **Italian models** | `dbmdz/bert-base-italian-cased`, `LorenzoDeMattei/GePpeTto` |
| **Multilingual models** | `bert-base-multilingual-cased` (mBERT), `ai-forever/mGPT` |
| **Treebanks** | Universal Dependencies v2.19: English-EWT, Italian-ISDT, parallel English-PUD and Italian-PUD |
| **Lens fitting** | Tuned Lens for GePpeTto trained on ISDT; Jacobians estimated on WikiText-103 (GPT-2) and ISDT (GePpeTto) |

## Method in brief

1. **Feature extraction.** For every word in the treebanks we take the hidden state of every layer (0 = embeddings), aligning subword tokens to UD words (first-subword pooling; last subword for GPT-2 on next-word prediction). Representations are stored once per model and layer and shared by all experiments.
2. **Probing.** L2-regularised logistic regression and a one-hidden-layer MLP predict the current word's UPOS (and the next word's, `upos_next`). Each probe has a **control probe** trained on fixed random tags per word type ([Hewitt & Liang, 2019](https://aclanthology.org/D19-1275/)); **selectivity** = task accuracy − control accuracy. Depth is summarised by the selectivity-weighted **centre of gravity** CoG<sub>norm</sub> on a relative depth axis τ = l / L.
3. **Representation similarity.** Linear CKA on 20,000 aligned tokens for all 13 × 7 BERT/DistilBERT layer pairs.
4. **Lenses.** Logit Lens, Tuned Lens (one affine translator per layer, trained against the final distribution) and a same-position Jacobian Lens. A **UPOS bridge** maps each layer's top-1 token to a part of speech, so category and exact-token commitment can be compared on the same positions.

## Interactive demo

A Streamlit app presents every experiment with plain-language explanations and a **"Key takeaway"** computed from the data on screen.

| | |
|---|---|
| <img src="docs/assets/demo_home.png" alt="Home page"><br>**Home**: main findings, where grammar sits in each model, suggested route | <img src="docs/assets/demo_lens.png" alt="Lens heatmap"><br>**Lens Heatmap**: type any sentence and watch the prediction form layer by layer |
| <img src="docs/assets/demo_compression.png" alt="Compression page"><br>**Compression**: BERT vs DistilBERT CKA matrix, 1:2 guess vs best match | <img src="docs/assets/demo_mgpt.png" alt="mGPT page"><br>**mGPT UPOS and Tokens**: category vs exact word, English vs Italian |

Further pages: **Probing** (any model, probe, task and baseline), **Crossling** (English vs Italian per model pair) and **Linear vs MLP**.

## Repository structure

```
src/
  lib/               shared code: model registry, data loading, subword alignment,
                     feature extraction, control tasks, metrics
  ws1_probing/       linear and MLP probes, baselines, next-word task
  ws2_compression/   linear CKA and the BERT / DistilBERT layer mapping
  ws3_crossling/     English vs Italian comparison (ΔCoG)
  ws4_lens/          Logit, Tuned and Jacobian lens, UPOS bridge
  viz/               shared plotting
scripts/             numbered entry points (00 data → 1x probing → 20 CKA → 3x lens → 40 crossling)
configs/             models, datasets and experiment settings (YAML)
app/                 Streamlit demo (pages/ = UI, tabs/ = data helpers)
tests/               pytest suite, run in CI on every pull request
docs/                data contracts, extraction notes, per-experiment results
report.pdf, poster.pdf
```

## Reproducing the results

**Setup** (Python 3.11):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
export PYTHONPATH=src                               # Windows: $env:PYTHONPATH = "src"
```

**Full pipeline from raw data** (a GPU is recommended for extraction and lens training):

```bash
python scripts/00_download_data.py        # UD treebanks
python scripts/02_build_word_tables.py    # word-level tables
python scripts/01_extract_features.py     # layer-wise hidden states (see docs/EXTRACTION.md)
python scripts/03_build_control.py        # control-task labels
python scripts/10_run_probing.py          # probes and baselines
python scripts/11_summarize_probing.py    # centres of gravity
python scripts/20_cka.py --model-a bert --model-b distilbert
python scripts/31_train_tuned_lens.py && python scripts/32_run_lenses.py
python scripts/40_crossling_report.py
```

Each script prints its options with `--help`. Extracted features and results are also hosted in the team's private Hugging Face organisation; see [docs/REMOTE_FEATURES.md](docs/REMOTE_FEATURES.md) for the pull scripts (`14_pull_probing_results.py`, `15_pull_ws4_lens.py`).

**Run the demo:**

```bash
streamlit run app/app.py
```

**Checks:**

```bash
ruff check src tests scripts app
python -m pytest -q -m "not slow"
```

## Team

Group 11, Human Language Technologies, M.Sc. in Computer Science (AI), University of Pisa, 2026.

| Member | Main responsibility |
|---|---|
| **Gianluca Panzani** | Model registry and data loading, linear and MLP probes, probing metrics, BERT vs GPT-2 comparison |
| **Filippo Gigante** | Data preparation, linear CKA and the BERT / DistilBERT compression study |
| **Matteo Salvini** | Logit, Tuned and Jacobian lenses, UPOS bridge |
| **Arcangelo Chinè** | English vs Italian analysis, Italian and multilingual feature extraction |
| **Marcin Czarnecki** | Subword-to-word alignment, feature extraction and control tasks, interactive demo |

The report and poster were written by the whole team.

## Development process

Work was planned as GitHub issues with one pull request per issue, reviewed by a teammate and checked by CI (ruff and pytest). Shared file formats are fixed in [docs/CONTRACTS.md](docs/CONTRACTS.md), the original plan is in [PROPOSAL.md](PROPOSAL.md) and the task breakdown in [docs/TODO.md](docs/TODO.md).

## Citation

```bibtex
@misc{hlt2026insidelm,
  title  = {Inside a Language Model: Probing and the Logit Lens},
  author = {Panzani, Gianluca and Gigante, Filippo and Salvini, Matteo and Chin{\`e}, Arcangelo and Czarnecki, Marcin},
  year   = {2026},
  note   = {Human Language Technologies project, University of Pisa},
  url    = {https://github.com/GianlucaPanzani/HLT_Project-LLMs_on_Probing_and_Logit_Lens}
}
```

## Main references

- J. Hewitt and P. Liang. *Designing and Interpreting Probes with Control Tasks.* EMNLP-IJCNLP 2019.
- nostalgebraist. *Interpreting GPT: the logit lens.* LessWrong, 2020.
- N. Belrose et al. *Eliciting Latent Predictions from Transformers with the Tuned Lens.* arXiv:2303.08112, 2023.
- S. Kornblith et al. *Similarity of Neural Network Representations Revisited.* ICML 2019.
- V. Sanh et al. *DistilBERT, a distilled version of BERT.* EMC² Workshop, NeurIPS 2019.

The full bibliography is in the [report](report.pdf).
