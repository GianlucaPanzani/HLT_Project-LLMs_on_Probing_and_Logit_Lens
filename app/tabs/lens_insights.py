"""Extra read-outs for the lens heatmap page: example sentences and the layer where predictions lock in.

No Streamlit calls: the page renders the returned values and figures.
"""

from __future__ import annotations

import plotly.graph_objects as go

# Short sentences chosen to show different behaviours (fixed phrases, agreement, function words).
EXAMPLES: dict[str, dict[str, str]] = {
    "gpt2": {
        "Fixed phrase": "The United States of America is a country in North America.",
        "Agreement": "The keys to the old cabinet are on the table.",
        "Simple sentence": "The cat sat on the mat.",
        "Numbers": "One, two, three, four, five, six, seven.",
    },
    "geppetto": {
        "Frase semplice": "Il gatto si è seduto sul tappeto.",
        "Accordo": "Le chiavi del vecchio armadio sono sul tavolo.",
        "Espressione fissa": "Roma è la capitale d'Italia.",
        "Numeri": "Uno, due, tre, quattro, cinque, sei, sette.",
    },
}


def commit_layers(top1: list[list[str]]) -> list[int]:
    """Earliest layer from which the top-1 prediction already equals the final one and never changes again.

    Parameters
    ----------
    top1
        Top-1 predicted token per layer and position, shape ``[L + 1][T]`` (row 0 = input embeddings,
        last row = final layer), as returned by ``tabs.lens_heatmap.compute_lens_grid``.

    Returns
    -------
    One layer index per position (``L`` when only the final layer has that prediction).
    """
    if not top1:
        return []
    num_rows = len(top1)
    width = len(top1[-1])
    if any(len(row) != width for row in top1):
        raise ValueError("Every layer must have the same number of positions.")
    out = []
    for pos in range(width):
        final = top1[-1][pos]
        layer = num_rows - 1
        while layer > 0 and top1[layer - 1][pos] == final:
            layer -= 1
        out.append(layer)
    return out


def commit_summary(commits: list[int], num_layers: int) -> dict[str, float]:
    """Mean commit layer and the share of positions decided before the last quarter of the network."""
    if not commits:
        return {"mean_layer": float("nan"), "mean_tau": float("nan"), "early_share": float("nan")}
    mean_layer = sum(commits) / len(commits)
    early = sum(1 for c in commits if c < 0.75 * num_layers) / len(commits)
    return {"mean_layer": mean_layer, "mean_tau": mean_layer / num_layers, "early_share": early}


def plot_commit_layers(labels: list[str], commits: list[int], correct: list[bool], num_layers: int) -> go.Figure:
    """Bar per position: the layer at which the final prediction locks in (green = correct next token)."""
    colors = ["#059669" if ok else "#94a3b8" for ok in correct]
    fig = go.Figure(
        go.Bar(
            x=list(range(len(commits))),
            y=commits,
            marker_color=colors,
            text=[str(c) for c in commits],
            textposition="outside",
            customdata=labels,
            hovertemplate="%{customdata}<br>locked in at layer %{y}<extra></extra>",
        )
    )
    fig.update_layout(
        height=300,
        margin={"l": 10, "r": 10, "t": 10, "b": 80},
        xaxis={"tickmode": "array", "tickvals": list(range(len(labels))), "ticktext": labels, "tickangle": -35},
        yaxis={"title": "Layer", "range": [0, num_layers + 1.5], "dtick": 2},
        plot_bgcolor="white",
        showlegend=False,
    )
    return fig
