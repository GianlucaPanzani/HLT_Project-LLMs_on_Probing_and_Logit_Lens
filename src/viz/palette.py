"""One colour per model, shared by the demo pages and the plotting helpers."""

from __future__ import annotations

MODEL_COLORS: dict[str, str] = {
    "bert": "#2563eb",
    "distilbert": "#60a5fa",
    "gpt2": "#059669",
    "bert_it": "#7c3aed",
    "geppetto": "#d97706",
    "mbert": "#db2777",
    "mgpt": "#0891b2",
}

PROBE_COLORS: dict[str, str] = {
    "linear": "#2563eb",
    "mlp": "#d97706",
}
