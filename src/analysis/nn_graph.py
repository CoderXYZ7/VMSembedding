"""
Nearest-neighbour graph of Voynich word embeddings.

For each of the top-N most frequent words, draws edges to its K nearest
neighbours in 64-d embedding space.  Nodes are positioned by UMAP 2D coords.
Edge opacity scales with cosine similarity.  Node size scales with frequency.

Usage:  python3 nn_graph.py [--top N] [--k K]   (default N=200, K=4)
Output: nn_graph.html
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
import plotly.offline as offline

DATA = Path("data")

SECTION_COLORS = {
    "Herbal":        "#4caf50",
    "Astronomical":  "#2196f3",
    "Balneological": "#9c27b0",
    "Zodiac":        "#ff9800",
    "Cosmological":  "#f44336",
    "Stars":         "#00bcd4",
    "Text-only":     "#795548",
    "Unknown":       "#9e9e9e",
}


def load(top_n: int):
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    emb   = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = emb / norms

    coords = np.load(DATA / "embeddings_2d.npy")
    stats  = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    top_words = (
        stats["frequency"]
        .reindex(words_ordered)
        .dropna()
        .nlargest(top_n)
        .index.tolist()
    )
    idxs     = [vocab[w] for w in top_words]
    vecs     = normed[idxs]
    xy       = coords[idxs]
    return top_words, vecs, xy, stats


def build_knn(vecs: np.ndarray, k: int):
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -1)
    # for each word, indices of k nearest (in the local top_n array)
    neighbors = np.argsort(-sim, axis=1)[:, :k]
    return sim, neighbors


def build_figure(words, vecs, xy, stats, sim, neighbors, k) -> go.Figure:
    n = len(words)
    sections = [
        stats.loc[w, "primary_section"] if w in stats.index else "Unknown"
        for w in words
    ]
    colors = [SECTION_COLORS.get(s, "#9e9e9e") for s in sections]

    log_freq = np.log1p([
        stats.loc[w, "frequency"] if w in stats.index else 1
        for w in words
    ])
    lmin, lmax = log_freq.min(), log_freq.max()
    sizes = 6 + 16 * (log_freq - lmin) / (lmax - lmin + 1e-9)

    # build edge traces (one segment per edge, grouped by similarity band)
    edge_x, edge_y, edge_opacity = [], [], []
    seen = set()
    for i in range(n):
        for j in neighbors[i]:
            pair = (min(i, j), max(i, j))
            if pair in seen:
                continue
            seen.add(pair)
            edge_x += [xy[i, 0], xy[j, 0], None]
            edge_y += [xy[i, 1], xy[j, 1], None]
            edge_opacity.append(float(sim[i, j]))

    # single edge trace with uniform opacity (Plotly doesn't support per-segment)
    mean_opacity = float(np.mean(edge_opacity)) if edge_opacity else 0.3
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode="lines",
        line=dict(color=f"rgba(100,100,100,{mean_opacity:.2f})", width=0.8),
        hoverinfo="skip",
        showlegend=False,
        name="_edges",
    )

    # one node trace per section for legend
    traces = [edge_trace]
    for sec, color in SECTION_COLORS.items():
        mask = [i for i, s in enumerate(sections) if s == sec]
        if not mask:
            continue
        hover = [
            f"<b>{words[i]}</b><br>"
            f"section: {sections[i]}<br>"
            f"freq: {int(stats.loc[words[i], 'frequency']) if words[i] in stats.index else '?'}<br>"
            f"context entropy: {stats.loc[words[i], 'context_entropy']:.2f}"
            if words[i] in stats.index else f"<b>{words[i]}</b>"
            for i in mask
        ]
        traces.append(go.Scatter(
            x=xy[mask, 0], y=xy[mask, 1],
            mode="markers+text",
            name=sec,
            marker=dict(color=color, size=[sizes[i] for i in mask],
                        opacity=0.85, line=dict(width=0.5, color="white")),
            text=[words[i] for i in mask],
            textfont=dict(size=7, color="rgba(30,30,30,0.6)"),
            textposition="top center",
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Voynich {k}-NN word graph — top {n} words "
              f"(UMAP 2D positions, edges = nearest neighbours in 64-d space)",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(title="Section", itemsizing="constant"),
        width=1200, height=850,
        margin=dict(l=20, r=20, t=80, b=20),
    )
    return fig


def main():
    top_n = 200
    k = 4
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--top" and i + 1 < len(args):
            top_n = int(args[i + 1])
        if arg == "--k" and i + 1 < len(args):
            k = int(args[i + 1])

    print(f"Loading top {top_n} words…")
    words, vecs, xy, stats = load(top_n)

    print(f"Building {k}-NN graph…")
    sim, neighbors = build_knn(vecs, k)

    fig = build_figure(words, vecs, xy, stats, sim, neighbors, k)

    out = "nn_graph.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")

    # print a few high-similarity edges
    seen = set()
    edges = []
    for i in range(len(words)):
        for j in neighbors[i]:
            pair = (min(i, j), max(i, j))
            if pair not in seen:
                seen.add(pair)
                edges.append((sim[i, j], words[i], words[j]))
    edges.sort(reverse=True)
    print(f"\nStrongest {k}-NN edges:")
    for score, w1, w2 in edges[:12]:
        s1 = stats.loc[w1, "primary_section"] if w1 in stats.index else "?"
        s2 = stats.loc[w2, "primary_section"] if w2 in stats.index else "?"
        print(f"  {w1:<20} {w2:<20} {score:.4f}  [{s1} / {s2}]")


if __name__ == "__main__":
    main()
