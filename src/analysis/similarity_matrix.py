"""
Pairwise cosine-similarity heatmap for the top-N Voynich words.

Rows and columns are sorted by hierarchical clustering (Ward linkage) so
similar words end up adjacent — revealing word families and paradigms.

Usage:  python3 similarity_matrix.py [--top N]   (default N=50)
Output: similarity_matrix.html
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
import plotly.graph_objects as go
import plotly.offline as offline

DATA = Path("data")


def load(top_n: int):
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    emb   = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = emb / norms

    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    # pick top_n by frequency
    top_words = (
        stats["frequency"]
        .reindex(words_ordered)
        .dropna()
        .nlargest(top_n)
        .index.tolist()
    )
    idxs = [vocab[w] for w in top_words]
    vecs = normed[idxs]
    return top_words, vecs, stats


def hierarchical_order(vecs: np.ndarray) -> np.ndarray:
    sim = vecs @ vecs.T
    # convert similarity to distance, clamp for numerical safety
    dist = np.clip(1 - sim, 0, 2)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="ward")
    return leaves_list(Z)


def section_color(word: str, stats: pd.DataFrame) -> str:
    COLORS = {
        "Herbal": "#4caf50", "Astronomical": "#2196f3",
        "Balneological": "#9c27b0", "Zodiac": "#ff9800",
        "Cosmological": "#f44336", "Stars": "#00bcd4",
        "Text-only": "#795548", "Unknown": "#9e9e9e",
    }
    sec = stats.loc[word, "primary_section"] if word in stats.index else "Unknown"
    return COLORS.get(sec, "#9e9e9e")


def build_figure(words: list[str], vecs: np.ndarray,
                 order: np.ndarray, stats: pd.DataFrame) -> go.Figure:
    words_sorted = [words[i] for i in order]
    vecs_sorted  = vecs[order]
    sim_matrix   = (vecs_sorted @ vecs_sorted.T).astype(float)

    # hover: show both words + similarity
    hover = np.array([
        [f"<b>{words_sorted[r]}</b> ↔ <b>{words_sorted[c]}</b><br>"
         f"similarity: {sim_matrix[r, c]:.3f}"
         for c in range(len(words_sorted))]
        for r in range(len(words_sorted))
    ])

    # section color bar for tick labels (colored by primary section)
    tick_colors = [section_color(w, stats) for w in words_sorted]

    fig = go.Figure(go.Heatmap(
        z=sim_matrix,
        x=words_sorted,
        y=words_sorted,
        colorscale="RdBu",
        zmid=0.0,
        zmin=-0.2, zmax=1.0,
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        colorbar=dict(title="cosine<br>similarity", thickness=14),
    ))

    # colour the axis tick labels by section
    fig.update_xaxes(
        tickfont=dict(size=9),
        tickangle=45,
        tickmode="array",
        tickvals=words_sorted,
        ticktext=[f'<span style="color:{c}">{w}</span>'
                  for w, c in zip(words_sorted, tick_colors)],
    )
    fig.update_yaxes(
        tickfont=dict(size=9),
        autorange="reversed",
        tickmode="array",
        tickvals=words_sorted,
        ticktext=[f'<span style="color:{c}">{w}</span>'
                  for w, c in zip(words_sorted, tick_colors)],
    )

    n = len(words_sorted)
    fig.update_layout(
        title=f"Voynich word similarity matrix — top {n} words "
              f"(hierarchically clustered, coloured by section)",
        width=max(700, n * 18 + 160),
        height=max(700, n * 18 + 160),
        margin=dict(l=120, r=40, t=80, b=120),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    return fig


def main():
    top_n = 50
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--top" and i + 2 < len(sys.argv):
            top_n = int(sys.argv[i + 2])

    print(f"Loading top {top_n} words…")
    words, vecs, stats = load(top_n)

    print("Computing hierarchical order…")
    order = hierarchical_order(vecs)

    print("Building similarity matrix…")
    fig = build_figure(words, vecs, order, stats)

    out = "similarity_matrix.html"
    offline.plot(fig, filename=out, auto_open=True)
    print(f"Saved → {out}")

    # print notable clusters
    words_sorted = [words[i] for i in order]
    sim = (vecs[order] @ vecs[order].T)
    print(f"\nMost similar pairs (excluding diagonal):")
    pairs = [(sim[r, c], words_sorted[r], words_sorted[c])
             for r in range(len(words_sorted))
             for c in range(r + 1, len(words_sorted))]
    pairs.sort(reverse=True)
    for score, w1, w2 in pairs[:15]:
        s1 = stats.loc[w1, "primary_section"] if w1 in stats.index else "?"
        s2 = stats.loc[w2, "primary_section"] if w2 in stats.index else "?"
        print(f"  {w1:<20} {w2:<20} {score:.4f}  [{s1} / {s2}]")


if __name__ == "__main__":
    main()
