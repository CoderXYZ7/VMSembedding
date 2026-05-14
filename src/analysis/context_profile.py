"""
Left/right context profile heatmap for the top Voynich words.

For each of the top-N words, counts what appears in positions
-2, -1, +1, +2 relative to that word.  The result is a matrix
(target_word × context_word × position) normalized to conditional
probabilities.  Displayed as a Plotly heatmap with words on rows and
the most informative context words on columns, split by left/right.

Usage:  python3 context_profile.py [--top N]   (default N=40)
Output: context_profile.html
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")
WINDOW = 2   # positions -2..-1 and +1..+2


def load(top_n: int):
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    stats    = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    top_words = list(stats.nlargest(top_n, "frequency").index)
    sec_map   = stats["primary_section"].to_dict()
    freq_map  = stats["frequency"].to_dict()
    return sents, top_words, sec_map, freq_map


def count_contexts(sents: list, top_words: set, window: int
                   ) -> dict[str, dict[int, Counter]]:
    """
    Returns: {target_word: {pos: Counter(context_word)}}
    pos ∈ {-2, -1, +1, +2}
    """
    ctx: dict[str, dict[int, Counter]] = {
        w: {p: Counter() for p in range(-window, window + 1) if p != 0}
        for w in top_words
    }
    for sent in sents:
        for i, w in enumerate(sent):
            if w not in ctx:
                continue
            for offset in range(-window, window + 1):
                if offset == 0:
                    continue
                j = i + offset
                if 0 <= j < len(sent):
                    ctx[w][offset][sent[j]] += 1
    return ctx


def top_context_words(ctx: dict, top_words: list, n: int = 30) -> tuple[list, list]:
    """Return the most informative left-context and right-context words."""
    left_total:  Counter = Counter()
    right_total: Counter = Counter()
    for w in top_words:
        for offset, cntr in ctx[w].items():
            if offset < 0:
                left_total.update(cntr)
            else:
                right_total.update(cntr)
    # exclude the target words themselves as context
    target_set = set(top_words)
    left_ctx  = [w for w, _ in left_total.most_common(n + 20)
                 if w not in target_set][:n]
    right_ctx = [w for w, _ in right_total.most_common(n + 20)
                 if w not in target_set][:n]
    return left_ctx, right_ctx


def build_matrix(ctx: dict, top_words: list, context_words: list,
                 side: str) -> np.ndarray:
    """
    side='left'  → positions -1, -2
    side='right' → positions +1, +2
    Returns shape (len(top_words), len(context_words)), row-normalized.
    """
    offsets = [-1, -2] if side == "left" else [1, 2]
    mat = np.zeros((len(top_words), len(context_words)), dtype=np.float32)
    cw_idx = {c: j for j, c in enumerate(context_words)}
    for i, w in enumerate(top_words):
        for off in offsets:
            for cw, cnt in ctx[w][off].items():
                if cw in cw_idx:
                    mat[i, cw_idx[cw]] += cnt
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return mat / row_sums


def build_figure(top_words: list, left_cw: list, right_cw: list,
                 left_mat: np.ndarray, right_mat: np.ndarray,
                 sec_map: dict) -> go.Figure:
    # Color the word axis labels by section
    SEC_COLORS = {
        "Herbal": "#4caf50", "Balneological": "#9c27b0",
        "Zodiac": "#ff9800", "Cosmological": "#f44336",
        "Stars": "#00bcd4",  "Text-only": "#795548", "Unknown": "#9e9e9e",
    }
    label_colors = [SEC_COLORS.get(sec_map.get(w, "Unknown"), "#9e9e9e")
                    for w in top_words]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Left context (positions −1, −2)",
                        "Right context (positions +1, +2)"],
        horizontal_spacing=0.06,
    )

    for col, (cw_list, mat) in enumerate([(left_cw, left_mat),
                                           (right_cw, right_mat)], start=1):
        fig.add_trace(go.Heatmap(
            z=mat,
            x=cw_list,
            y=top_words,
            colorscale="YlOrRd",
            showscale=(col == 2),
            colorbar=dict(title="cond. prob", thickness=12, x=1.01),
            hovertemplate=(
                "target=%{y}<br>context=%{x}<br>P=%{z:.4f}<extra></extra>"
            ),
        ), row=1, col=col)

    # Color y-axis labels by section (annotations)
    annotations = []
    for row_i, w in enumerate(top_words):
        color = SEC_COLORS.get(sec_map.get(w, "Unknown"), "#9e9e9e")
        for col in [1, 2]:
            annotations.append(dict(
                x=-0.01 if col == 1 else 0.51,
                y=row_i,
                xref="paper", yref=f"y{'' if col==1 else '2'}",
                text=w,
                showarrow=False,
                font=dict(size=9, color=color),
                xanchor="right",
            ))

    fig.update_layout(
        title=f"Voynich context profile — top {len(top_words)} words × "
              f"top {len(left_cw)} context words",
        width=1400, height=max(500, 16 * len(top_words)),
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=110, r=60, t=80, b=60),
    )
    fig.update_xaxes(tickfont=dict(size=8), tickangle=45)
    fig.update_yaxes(tickfont=dict(size=9))
    return fig


def print_summary(ctx: dict, top_words: list):
    print(f"\n  Context profiles for top {len(top_words)} words")
    print("  Most constrained right-contexts (lowest Shannon entropy at +1):")
    entropies = []
    for w in top_words:
        cntr = ctx[w][1]
        total = sum(cntr.values())
        if total == 0:
            continue
        probs = np.array(list(cntr.values())) / total
        h = -np.sum(probs * np.log2(probs + 1e-12))
        entropies.append((h, w, cntr.most_common(3)))
    entropies.sort()
    for h, w, top3 in entropies[:12]:
        top3_str = "  ".join(f"{c}({n})" for c, n in top3)
        print(f"    {w:<18} H(+1)={h:.2f}  top: {top3_str}")


def main():
    top_n = 40
    for i, a in enumerate(sys.argv[1:]):
        if a == "--top" and i + 2 <= len(sys.argv) - 1:
            top_n = int(sys.argv[i + 2])

    print(f"Loading (top_n={top_n})…")
    sents, top_words, sec_map, freq_map = load(top_n)
    top_set = set(top_words)

    print("Counting context windows…")
    ctx = count_contexts(sents, top_set, WINDOW)

    print_summary(ctx, top_words)

    left_cw, right_cw = top_context_words(ctx, top_words, n=30)
    left_mat  = build_matrix(ctx, top_words, left_cw,  "left")
    right_mat = build_matrix(ctx, top_words, right_cw, "right")

    print("\nBuilding figure…")
    fig = build_figure(top_words, left_cw, right_cw, left_mat, right_mat, sec_map)
    out = "context_profile.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
