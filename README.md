# HLT Group 11: Inside a Language Model, Probing and the Logit Lens

Layer-by-layer analysis of frozen Transformers with supervised probing (UPOS) and the logit/tuned/Jacobian lens.

- How to work on an issue (people and coding agents): [AGENTS.md](AGENTS.md)
- Specification: [PROPOSAL.md](PROPOSAL.md)
- Who does what and when: [docs/TODO.md](docs/TODO.md)
- File and data formats: [docs/CONTRACTS.md](docs/CONTRACTS.md)

## Layout

```
src/lib/             shared code (loaders, alignment, features, metrics); changes via PR
src/ws1_probing/     WS1 probes and baselines
src/ws2_compression/ WS2 BERT vs DistilBERT, CKA
src/ws3_crossling/   WS3 English vs Italian
src/ws4_lens/        WS4 lens spectrum
src/viz/             shared plots
scripts/             runnable entry points
configs/             model, dataset and experiment settings
app/                 Streamlit demo
notebooks/           personal exploration, prefix the file with your name
tests/               unit tests
docs/                plans and contracts
data/ features/ results/ checkpoints/   generated, not committed
```

Run code and notebooks with `PYTHONPATH=src` so that `from lib.data import ...` works.

## Setup

Use Python 3.11 and run commands from the repository root, preferably in a virtual environment.

```bash
python -m pip install -r requirements.txt
```

## Data and extracted features

The extracted features and processed training data used by the probes are stored in private Hugging Face dataset repositories under the `hlt-group11` organization because of their size. The `hlt-group11/features` repository contains the layer representations, extraction metadata and matching word tables. Access requires an authorized Hugging Face account. Contact the project maintainers to request access, then authenticate with `hf auth login`.

Features can be streamed in batches to limit local disk usage. Instructions for accessing the shared data and rebuilding the training inputs are provided in [REMOTE_FEATURES.md](docs/REMOTE_FEATURES.md) and [EXTRACTION.md](docs/EXTRACTION.md).

## Interactive demo

The demo requires the saved experiment results. After authenticating with an account that has access to the private group datasets, download the results and lens checkpoints and build the summaries with:

```bash
PYTHONPATH=src python scripts/14_pull_probing_results.py
PYTHONPATH=src python scripts/15_pull_ws4_lens.py
hf download hlt-group11/datasets results/cka/bert__vs__distilbert__ewt.parquet --repo-type dataset --revision de35fa8df313bb9497add1b65797f345e9b65ef4 --local-dir .
PYTHONPATH=src python scripts/11_summarize_probing.py
PYTHONPATH=src python scripts/40_crossling_report.py
```

The live Lens Heatmap also loads pretrained model weights from Hugging Face on first use. These downloads are cached locally. Launch the Streamlit app with:

```bash
PYTHONPATH=src streamlit run app/app.py
```

Pages are discovered automatically from `app/pages/[0-9][0-9]_*.py`. Add a new page by creating a file there; no edit to the router is needed. See [app/PAGES.md](app/PAGES.md) for page ownership and the UI/helper separation rules.

## Checks

```bash
ruff check src tests scripts app
PYTHONPATH=src python -m pytest -q -m "not slow"
```

Tests marked `slow` may require model downloads or local datasets. Run the full suite with `PYTHONPATH=src python -m pytest -q` when these prerequisites are available.

## Workflow
Tasks are GitHub issues grouped by milestone; the overview is in [docs/TODO.md](docs/TODO.md). Open one PR per issue (`Closes #N`). CI (lint and tests) runs on PRs only.
