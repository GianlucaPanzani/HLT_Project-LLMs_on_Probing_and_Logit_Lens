# HLT Group 11: Inside a Language Model, Probing and the Logit Lens

Layer-by-layer analysis of frozen Transformers with supervised probing (UPOS) and the logit/tuned/Jacobian lens.

- How to work on an issue (people and coding agents): [AGENTS.md](AGENTS.md)
- Specification: [PROPOSAL.md](PROPOSAL.md)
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
results/             experimental metrics, predictions and plots, included in Git
data/ features/ checkpoints/   external inputs and model weights
```

Run code and notebooks with `PYTHONPATH=src` so that `from lib.data import ...` works.

## Setup
```
pip install -r requirements.txt
```

## Interactive demo

The Streamlit app uses sidebar multipage navigation (issue A5). Launch it with:

```bash
PYTHONPATH=src streamlit run app/app.py
```

Pages are discovered automatically from `app/pages/[0-9][0-9]_*.py`. Add a new page by creating a file there; no edit to the router is needed. See [app/PAGES.md](app/PAGES.md) for page ownership and the UI/helper separation rules.

## Workflow
Tasks are tracked in GitHub issues. Open one PR per issue (`Closes #N`). CI (lint and tests) runs on PRs only.

## Results and external inputs

The clone includes metrics and predictions in `results/`, plots and workstream notes in [docs/results](docs/results/), and notebooks with saved outputs. The data-backed dashboard pages use these included results.

The live Lens Heatmap also requires the decoder weights and lens checkpoints. Backbone weights are loaded through Hugging Face on first use. With access to the private group datasets, download lens checkpoints from the repository root with:

```bash
PYTHONPATH=src python scripts/15_pull_ws4_lens.py --checkpoints-only
```

To reproduce training and extraction, obtain external datasets and features following [EXTRACTION.md](docs/EXTRACTION.md) and [REMOTE_FEATURES.md](docs/REMOTE_FEATURES.md). Training word tables, feature arrays and checkpoints stay on external storage.

To refresh the experimental results from the group's private Hugging Face datasets and regenerate summaries:

```bash
PYTHONPATH=src python scripts/14_pull_probing_results.py
PYTHONPATH=src python scripts/15_pull_ws4_lens.py
hf download hlt-group11/datasets results/cka/bert__vs__distilbert__ewt.parquet --repo-type dataset --revision de35fa8df313bb9497add1b65797f345e9b65ef4 --local-dir .
PYTHONPATH=src python scripts/11_summarize_probing.py
PYTHONPATH=src python scripts/40_crossling_report.py
```

These refresh commands replace local outputs. Review changes before committing updated results.

## Report and poster

Report materials belong under `docs/report/`. The completed probing text, Typst sources, bibliography, SVG figures and `docs/report/Academic Research Poster - A1.pdf` are currently on the local `r1-probing-report` branch. They still need integration into this delivery branch. The Markdown section files in this checkout are placeholders.
