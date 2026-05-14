"""
Pointwise Mutual Information (PMI) analysis for Voynich bigrams.

PMI(w1, w2) = log2( P(w1,w2) / (P(w1) * P(w2)) )

Unlike raw bigram frequency, PMI normalises for word frequency so it finds
truly strong collocations rather than just common word pairs.  We also compute
PPMI (positive PMI, floored at 0) and NPMI (normalised to [-1, 1]).

Inputs:  data/metadata.csv (word occurrences with line_idx)
Outputs: data/pmi.csv
         pmi_heatmap.html  (top-N words × top-N words PMI heatmap)

Usage:  python3 pmi.py [--top N]    (default N=40)
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import math
import plotly.graph_objects as go
import plotly.offline as offline

DATA = Path("data")

SECTION_COLORS = {
    "Herbal":        "#4caf50",
    "Balneological": "#9c27b0",
    "Zodiac":        "#ff9800",
    "Cosmological":  "#f44336",
    "Stars":         "#00bcd4",
    "Text-only":     "#795548",
    "Unknown":       "#9e9e9e",
}


def compute_pmi(meta: pd.DataFrame, window: int = 1) -> pd.DataFrame:
    """Compute bigram PMI within a sliding window on lines."""
    word_counts: Counter = Counter(meta["word"])
    total_tokens = sum(word_counts.values())
    bigram_counts: Counter = Counter()

    for _, line_df in meta.groupby("line_idx"):
        tokens = line_df.sort_values("token_idx")["word"].tolist()
        for i, w1 in enumerate(tokens):
            for j in range(i + 1, min(i + window + 1, len(tokens))):
                w2 = tokens[j]
                bigram_counts[(w1, w2)] += 1
                bigram_counts[(w2, w1)] += 1  # symmetric

    total_bigrams = sum(bigram_counts.values())

    rows = []
    for (w1, w2), cnt in bigram_counts.items():
        if w1 >= w2:  # store each pair once
            continue
        p_w1 = word_counts[w1] / total_tokens
        p_w2 = word_counts[w2] / total_tokens
        p_12 = cnt / total_bigrams
        if p_12 == 0 or p_w1 == 0 or p_w2 == 0:
            continue
        pmi  = math.log2(p_12 / (p_w1 * p_w2))
        ppmi = max(0.0, pmi)
        npmi = pmi / (-math.log2(p_12))  # normalised PMI ∈ [-1, 1]
        rows.append({
            "w1": w1, "w2": w2,
            "count": cnt,
            "pmi": round(pmi, 4),
            "ppmi": round(ppmi, 4),
            "npmi": round(npmi, 4),
            "freq_w1": word_counts[w1],
            "freq_w2": word_counts[w2],
        })

    return pd.DataFrame(rows).sort_values("npmi", ascending=False)


def section_color(word: str, stats: pd.DataFrame) -> str:
    sec = stats.loc[word, "primary_section"] if word in stats.index else "Unknown"
    return SECTION_COLORS.get(sec, "#9e9e9e")


def build_heatmap(top_words: list[str], pmi_df: pd.DataFrame,
                  stats: pd.DataFrame) -> go.Figure:
    n = len(top_words)
    idx = {w: i for i, w in enumerate(top_words)}
    matrix = np.zeros((n, n))
    for _, row in pmi_df[
        pmi_df["w1"].isin(idx) & pmi_df["w2"].isin(idx)
    ].iterrows():
        i, j = idx[row["w1"]], idx[row["w2"]]
        matrix[i, j] = row["npmi"]
        matrix[j, i] = row["npmi"]
    np.fill_diagonal(matrix, 1.0)  # self-PMI = max

    hover = np.array([
        [f"<b>{top_words[r]}</b> ↔ <b>{top_words[c]}</b><br>"
         f"NPMI: {matrix[r, c]:.3f}"
         for c in range(n)]
        for r in range(n)
    ])

    tick_colors = [section_color(w, stats) for w in top_words]
    tick_labels = [f'<span style="color:{c}">{w}</span>'
                   for w, c in zip(top_words, tick_colors)]

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=top_words,
        y=top_words,
        colorscale="RdBu",
        zmid=0.0, zmin=-0.4, zmax=1.0,
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        colorbar=dict(title="NPMI", thickness=14),
    ))
    fig.update_xaxes(tickangle=45, tickfont=dict(size=9),
                     tickmode="array", tickvals=top_words, ticktext=tick_labels)
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=9),
                     tickmode="array", tickvals=top_words, ticktext=tick_labels)
    fig.update_layout(
        title=f"Voynich NPMI heatmap — top {n} words by frequency "
              f"(coloured by section, NPMI ∈ [–1, 1])",
        width=max(700, n * 18 + 160),
        height=max(700, n * 18 + 160),
        margin=dict(l=130, r=40, t=80, b=130),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    return fig


def main():
    top_n = 40
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--top" and i + 1 < len(args):
            top_n = int(args[i + 1])

    print("Loading metadata…")
    meta  = pd.read_csv(DATA / "metadata.csv")
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    print("Computing PMI (window=1 adjacent words on same line)…")
    pmi_df = compute_pmi(meta, window=1)

    out_csv = DATA / "pmi.csv"
    pmi_df.to_csv(out_csv, index=False)
    print(f"  {len(pmi_df):,} word pairs → {out_csv}")

    # top collocations by NPMI (require count >= 5)
    strong = pmi_df[pmi_df["count"] >= 5].nlargest(20, "npmi")
    print(f"\nTop 20 collocations by NPMI (count ≥ 5):")
    for _, row in strong.iterrows():
        s1 = stats.loc[row.w1, "primary_section"] if row.w1 in stats.index else "?"
        s2 = stats.loc[row.w2, "primary_section"] if row.w2 in stats.index else "?"
        print(f"  {row.w1:<20} {row.w2:<20} NPMI={row.npmi:.3f}  "
              f"count={int(row['count'])}  [{s1}/{s2}]")

    # anti-collocations (strong avoidance)
    avoid = pmi_df[pmi_df["count"] >= 5].nsmallest(10, "npmi")
    print(f"\nTop 10 anti-collocations (strong avoidance):")
    for _, row in avoid.iterrows():
        print(f"  {row.w1:<20} {row.w2:<20} NPMI={row.npmi:.3f}  count={int(row['count'])}")

    print(f"\nBuilding NPMI heatmap (top {top_n} by frequency)…")
    top_words = (
        stats["frequency"].nlargest(top_n).index.tolist()
    )
    fig = build_heatmap(top_words, pmi_df, stats)
    out_html = "pmi_heatmap.html"
    offline.plot(fig, filename=out_html, auto_open=False)
    print(f"Saved → {out_html}")


if __name__ == "__main__":
    main()
