"""
Vocabulary drift heatmap for the Voynich Manuscript.

Shows how the relative frequency of the top-N most common words changes
across the manuscript (binned into folio windows).  Each cell is:
    log1p(word_count_in_window / window_total_tokens * 1000)
normalised to [0, 1] per word (row-wise) so rare words are as visible
as common ones.

Usage:  python3 vocab_drift.py [--top N] [--bins B]
        default N=40, B=20
Output: vocab_drift.html
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
import plotly.offline as offline

DATA = Path("data")


def load(top_n: int, n_bins: int):
    meta = pd.read_csv(DATA / "metadata.csv")
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    top_words = (
        stats["frequency"]
        .nlargest(top_n)
        .index.tolist()
    )

    folio_min = meta["folio_idx"].min()
    folio_max = meta["folio_idx"].max()
    bin_edges = np.linspace(folio_min, folio_max + 1, n_bins + 1)
    meta["bin"] = pd.cut(meta["folio_idx"], bins=bin_edges, labels=False, right=False)

    # bin labels (folio range per bin)
    bin_labels = [
        f"f{int(bin_edges[i])}–{int(bin_edges[i+1]-1)}"
        for i in range(n_bins)
    ]

    all_bins = list(range(n_bins))
    sub = meta[meta["word"].isin(top_words)].copy()
    pivot = (
        sub.groupby(["bin", "word"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_bins, columns=top_words, fill_value=0)
    )
    bin_totals = meta.groupby("bin").size().reindex(all_bins, fill_value=1)
    pivot = pivot.div(bin_totals, axis=0).fillna(0) * 1000  # per-mille

    # row-normalise each word so rare words show variation too
    word_max = pivot.max(axis=0).replace(0, 1)
    normalised = pivot.div(word_max, axis=1)

    return top_words, bin_labels, pivot, normalised, stats


def section_color(word: str, stats: pd.DataFrame) -> str:
    COLORS = {
        "Herbal": "#4caf50", "Astronomical": "#2196f3",
        "Balneological": "#9c27b0", "Zodiac": "#ff9800",
        "Cosmological": "#f44336", "Stars": "#00bcd4",
        "Text-only": "#795548", "Unknown": "#9e9e9e",
    }
    sec = stats.loc[word, "primary_section"] if word in stats.index else "Unknown"
    return COLORS.get(sec, "#9e9e9e")


def build_figure(top_words, bin_labels, raw_pivot, norm_pivot, stats) -> go.Figure:
    tick_colors = [section_color(w, stats) for w in top_words]
    y_ticktext = [
        f'<span style="color:{c}">{w}</span>'
        for w, c in zip(top_words, tick_colors)
    ]

    hover = np.array([
        [
            f"<b>{top_words[wi]}</b> — window {bin_labels[bi]}<br>"
            f"rate: {raw_pivot.iloc[bi, wi]:.2f}‰<br>"
            f"normalised: {norm_pivot.iloc[bi, wi]:.2f}"
            for bi in range(len(bin_labels))
        ]
        for wi in range(len(top_words))
    ])

    fig = go.Figure(go.Heatmap(
        z=norm_pivot.values.T,
        x=bin_labels,
        y=top_words,
        colorscale="Viridis",
        zmin=0, zmax=1,
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        colorbar=dict(
            title="relative<br>frequency<br>(row-norm.)",
            thickness=14,
            tickvals=[0, 0.5, 1.0],
            ticktext=["0", "0.5", "peak"],
        ),
    ))

    fig.update_yaxes(
        tickmode="array",
        tickvals=top_words,
        ticktext=y_ticktext,
        tickfont=dict(size=9),
        autorange="reversed",
    )
    fig.update_xaxes(tickangle=45, tickfont=dict(size=9))

    n_words = len(top_words)
    n_bins  = len(bin_labels)
    fig.update_layout(
        title=f"Voynich vocabulary drift — top {n_words} words across {n_bins} folio windows "
              f"(row-normalised, coloured by primary section)",
        width=max(900, n_bins * 36 + 220),
        height=max(600, n_words * 16 + 180),
        margin=dict(l=140, r=80, t=80, b=140),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    return fig


def main():
    top_n = 40
    n_bins = 20
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--top" and i + 1 < len(args):
            top_n = int(args[i + 1])
        if arg == "--bins" and i + 1 < len(args):
            n_bins = int(args[i + 1])

    print(f"Loading top {top_n} words across {n_bins} folio windows…")
    top_words, bin_labels, raw_pivot, norm_pivot, stats = load(top_n, n_bins)

    print("Building drift heatmap…")
    fig = build_figure(top_words, bin_labels, raw_pivot, norm_pivot, stats)

    out = "vocab_drift.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")

    # print words with highest drift (max / mean ratio)
    max_rate   = raw_pivot.max(axis=0)
    mean_rate  = raw_pivot.mean(axis=0).replace(0, 1e-9)
    peak_ratio = (max_rate / mean_rate).sort_values(ascending=False)
    print(f"\nMost drift-concentrated words (peak/mean ratio):")
    for w, ratio in peak_ratio.head(10).items():
        peak_bin = bin_labels[raw_pivot[w].argmax()]
        sec = stats.loc[w, "primary_section"] if w in stats.index else "?"
        print(f"  {w:<20} {ratio:.1f}x peak  @ {peak_bin}  [{sec}]")


if __name__ == "__main__":
    main()
