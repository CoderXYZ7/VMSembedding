"""
Section-distinctive vocabulary analysis for the Voynich Manuscript.

For each manuscript section, identifies words that appear disproportionately
often using a TF-IDF-style score:
    distinctiveness = (word_freq_in_section / section_total)
                    / (word_freq_global / global_total)

Produces an interactive HTML heatmap (sections × top distinctive words)
and prints the top-10 most distinctive words per section.

Usage:  python3 section_vocab.py [--top N]   (default N=12)
Output: section_vocab.html
"""

import sys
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

SECTIONS_ORDER = ["Herbal", "Balneological", "Zodiac",
                  "Cosmological", "Stars", "Text-only", "Unknown"]


def load(top_n_per_section: int):
    meta = pd.read_csv(DATA / "metadata.csv")

    # section × word frequency matrix
    pivot = (
        meta.groupby(["section", "word"])
        .size()
        .unstack(fill_value=0)
    )

    section_totals = pivot.sum(axis=1)
    global_total   = section_totals.sum()
    global_freq    = pivot.sum(axis=0)

    # relative frequency per section
    tf  = pivot.div(section_totals, axis=0)
    # global relative frequency
    gf  = global_freq / global_total
    # distinctiveness ratio (add small epsilon to avoid div/0 on hapax)
    dist = tf.div(gf + 1e-9)

    sections = [s for s in SECTIONS_ORDER if s in dist.index]

    # For each section pick top_n most distinctive words
    # filter first (>= 2 in section, >= 3 globally), then rank by distinctiveness
    all_words = pivot.columns.tolist()
    chosen = set()
    top_per_section: dict[str, list[str]] = {}
    for sec in sections:
        eligible = [w for w in all_words
                    if pivot.loc[sec, w] >= 2 and global_freq[w] >= 3]
        top = sorted(eligible, key=lambda w: -dist.loc[sec, w])[:top_n_per_section]
        top_per_section[sec] = top
        chosen.update(top)

    # build display matrix: rows=sections, cols=chosen words (sorted globally)
    words_sorted = sorted(chosen, key=lambda w: -global_freq[w])
    matrix = dist.reindex(index=sections, columns=words_sorted).fillna(0)
    freq_matrix = pivot.reindex(index=sections, columns=words_sorted).fillna(0)

    return sections, words_sorted, matrix, freq_matrix, top_per_section, global_freq


def build_figure(sections, words, matrix, freq_matrix) -> go.Figure:
    hover = np.array([
        [f"<b>{words[c]}</b> in {sections[r]}<br>"
         f"distinctiveness: {matrix.iloc[r, c]:.2f}x<br>"
         f"count in section: {int(freq_matrix.iloc[r, c])}<br>"
         f"global freq: {int(freq_matrix.iloc[:, c].sum())}"
         for c in range(len(words))]
        for r in range(len(sections))
    ])

    z = np.log1p(matrix.values)  # log scale looks nicer

    tick_colors = [SECTION_COLORS.get(s, "#9e9e9e") for s in sections]
    y_labels = [f'<span style="color:{c}">{s}</span>'
                for s, c in zip(sections, tick_colors)]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=words,
        y=sections,
        colorscale="YlOrRd",
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        colorbar=dict(
            title="log(distinctiveness)",
            thickness=14,
            tickvals=[0, np.log1p(1), np.log1p(2), np.log1p(5), np.log1p(10)],
            ticktext=["1×", "2×", "3×", "6×", "11×"],
        ),
    ))

    fig.update_yaxes(
        tickmode="array",
        tickvals=sections,
        ticktext=y_labels,
        tickfont=dict(size=11),
    )
    fig.update_xaxes(
        tickangle=45,
        tickfont=dict(size=9),
    )

    n_words = len(words)
    fig.update_layout(
        title="Voynich section-distinctive vocabulary "
              "(how much more frequent is each word in this section vs. globally?)",
        width=max(900, n_words * 16 + 200),
        height=460,
        margin=dict(l=140, r=60, t=80, b=140),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    return fig


def main():
    top_n = 12
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--top" and i + 2 < len(sys.argv):
            top_n = int(sys.argv[i + 2])

    print(f"Computing section distinctiveness (top {top_n} per section)…")
    sections, words, matrix, freq_matrix, top_per_section, global_freq = load(top_n)

    print("\nMost distinctive words by section:")
    for sec in sections:
        words_str = "  ".join(f"{w}({matrix.loc[sec, w]:.1f}x)"
                               for w in top_per_section[sec][:8])
        print(f"  {sec:<16} {words_str}")

    print("\nBuilding heatmap…")
    fig = build_figure(sections, words, matrix, freq_matrix)

    out = "section_vocab.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
