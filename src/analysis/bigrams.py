"""
Bigram analysis for the Voynich Manuscript.

Extracts the most common adjacent word pairs from sentences.json and produces:
  - Console report of top bigrams with section breakdown
  - data/bigrams.csv  — full bigram frequency table
  - bigrams_heatmap.html — Plotly heatmap of top-N × top-N word co-occurrences
  - bigrams_network.html — Plotly network graph of top bigrams

Usage:  python3 bigrams.py [--top N]   (default N=30)
"""

import sys
import json
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path
import plotly.graph_objects as go
import plotly.offline as offline

DATA = Path("data")


def load():
    with open(DATA / "sentences.json") as f:
        sentences = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    return sentences, meta, stats


def extract_bigrams(sentences: list[list[str]]) -> Counter:
    counts: Counter = Counter()
    for sent in sentences:
        for i in range(len(sent) - 1):
            counts[(sent[i], sent[i + 1])] += 1
    return counts


def bigram_report(bigrams: Counter, stats: pd.DataFrame, top_n: int = 30):
    print(f"\nTop {top_n} bigrams by frequency:")
    print(f"  {'bigram':<30} {'count':>6}  {'w1_sec':<16} {'w2_sec'}")
    print(f"  {'-'*30} {'-'*6}  {'-'*16} -------")
    for (w1, w2), cnt in bigrams.most_common(top_n):
        s1 = stats.loc[w1, "primary_section"] if w1 in stats.index else "?"
        s2 = stats.loc[w2, "primary_section"] if w2 in stats.index else "?"
        print(f"  {w1+' '+w2:<30} {cnt:>6}  {s1:<16} {s2}")


def save_csv(bigrams: Counter):
    rows = [{"w1": w1, "w2": w2, "count": cnt} for (w1, w2), cnt in bigrams.most_common()]
    df = pd.DataFrame(rows)
    path = DATA / "bigrams.csv"
    df.to_csv(path, index=False)
    print(f"\n  {len(df):,} unique bigrams → {path}")
    return df


def heatmap(bigrams: Counter, stats: pd.DataFrame, top_n: int = 30) -> go.Figure:
    top_words = [w for w, _ in
                 Counter({w: stats.loc[w, "frequency"] if w in stats.index else 0
                          for pair in bigrams for w in pair}).most_common(top_n)]

    matrix = np.zeros((top_n, top_n), dtype=int)
    word_idx = {w: i for i, w in enumerate(top_words)}
    for (w1, w2), cnt in bigrams.items():
        if w1 in word_idx and w2 in word_idx:
            matrix[word_idx[w1], word_idx[w2]] = cnt

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=top_words, y=top_words,
        colorscale="Blues",
        hoverongaps=False,
        hovertemplate="<b>%{y} → %{x}</b><br>count: %{z}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Voynich bigram co-occurrence — top {top_n} words (row → col)",
        xaxis=dict(title="word 2 (follows)", tickfont=dict(size=10)),
        yaxis=dict(title="word 1 (precedes)", tickfont=dict(size=10), autorange="reversed"),
        width=900, height=860,
        margin=dict(l=80, r=20, t=60, b=80),
    )
    return fig


def network(bigrams: Counter, stats: pd.DataFrame, top_n: int = 60) -> go.Figure:
    top_pairs = bigrams.most_common(top_n)
    max_cnt = top_pairs[0][1]

    # collect unique words
    words_in = {w for pair, _ in top_pairs for w in pair}
    word_list = list(words_in)

    # simple circular layout
    n = len(word_list)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {w: (np.cos(a), np.sin(a)) for w, a in zip(word_list, angles)}

    edge_x, edge_y = [], []
    for (w1, w2), cnt in top_pairs:
        x0, y0 = pos[w1]
        x1, y1 = pos[w2]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=0.8, color="#aaa"),
        hoverinfo="none", showlegend=False,
    )

    node_x = [pos[w][0] for w in word_list]
    node_y = [pos[w][1] for w in word_list]
    node_freq = [int(stats.loc[w, "frequency"]) if w in stats.index else 3 for w in word_list]
    node_sec  = [stats.loc[w, "primary_section"] if w in stats.index else "?" for w in word_list]

    COLORS = {"Herbal": "#4caf50", "Stars": "#00bcd4", "Balneological": "#9c27b0",
              "Astronomical": "#2196f3", "Zodiac": "#ff9800",
              "Cosmological": "#f44336", "Text-only": "#795548", "Unknown": "#9e9e9e"}

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=word_list,
        textposition="top center",
        textfont=dict(size=8),
        marker=dict(
            size=[4 + 14 * np.log1p(f) / np.log1p(max(node_freq)) for f in node_freq],
            color=[COLORS.get(s, "#9e9e9e") for s in node_sec],
            line=dict(width=0.5, color="white"),
        ),
        hovertemplate="<b>%{text}</b><br>freq: %{customdata[0]}<br>section: %{customdata[1]}<extra></extra>",
        customdata=list(zip(node_freq, node_sec)),
        showlegend=False,
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=f"Voynich bigram network — top {top_n} pairs",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=20, r=20, t=60, b=20),
        width=900, height=900,
    )
    return fig


def main():
    top_n = 30
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--top" and i + 1 < len(sys.argv) - 1:
            top_n = int(sys.argv[i + 2])

    print("Loading data…")
    sentences, meta, stats = load()
    print(f"  {len(sentences):,} sentences")

    print("Extracting bigrams…")
    bigrams = extract_bigrams(sentences)
    print(f"  {len(bigrams):,} unique bigrams, {sum(bigrams.values()):,} total occurrences")

    bigram_report(bigrams, stats, top_n)
    save_csv(bigrams)

    print("\nBuilding heatmap…")
    fig_h = heatmap(bigrams, stats, top_n)
    offline.plot(fig_h, filename="bigrams_heatmap.html", auto_open=False)
    print("  → bigrams_heatmap.html")

    print("Building network…")
    fig_n = network(bigrams, stats, top_n * 2)
    offline.plot(fig_n, filename="bigrams_network.html", auto_open=False)
    print("  → bigrams_network.html")


if __name__ == "__main__":
    main()
