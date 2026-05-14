"""
Character-level n-gram analysis of EVA-transcribed Voynich words.

Computes:
  - Unigram, bigram, trigram frequency tables
  - Character transition matrix (bigram conditional probabilities)
  - Over/under-represented bigrams vs a unigram independence baseline
  - Interactive heatmaps: raw bigram counts and log-odds surprise

Usage:  python3 char_ngrams.py
Output: char_ngrams.html
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")

EVA = list("acdefghiklmnopqrstvxyz")   # 22 chars


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    words = [w for s in sents for w in s]
    return words, sents


def count_ngrams(words: list[str]):
    uni: Counter = Counter()
    bi:  Counter = Counter()
    tri: Counter = Counter()
    for w in words:
        padded = f"^{w}$"          # ^ = word-start, $ = word-end sentinels
        for c in padded:
            uni[c] += 1
        for i in range(len(padded) - 1):
            bi[padded[i], padded[i+1]] += 1
        for i in range(len(padded) - 2):
            tri[padded[i], padded[i+1], padded[i+2]] += 1
    return uni, bi, tri


def transition_matrix(uni: Counter, bi: Counter, chars: list[str]) -> np.ndarray:
    """P(next | current)  — rows=current, cols=next."""
    n = len(chars)
    idx = {c: i for i, c in enumerate(chars)}
    mat = np.zeros((n, n))
    for (c1, c2), count in bi.items():
        if c1 in idx and c2 in idx:
            mat[idx[c1], idx[c2]] = count
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return mat / row_sums


def log_odds_matrix(uni: Counter, bi: Counter, chars: list[str]) -> np.ndarray:
    """log2( P(c1,c2) / (P(c1)*P(c2)) ) — positive = more common than chance."""
    total_uni = sum(uni[c] for c in chars)
    total_bi  = sum(bi[c1, c2] for c1 in chars for c2 in chars
                    if (c1, c2) in bi)
    idx = {c: i for i, c in enumerate(chars)}
    n = len(chars)
    mat = np.full((n, n), float("nan"))
    for c1 in chars:
        for c2 in chars:
            cnt = bi.get((c1, c2), 0)
            if cnt == 0:
                continue
            p12  = cnt / total_bi
            p1   = uni.get(c1, 0) / total_uni
            p2   = uni.get(c2, 0) / total_uni
            if p1 > 0 and p2 > 0:
                mat[idx[c1], idx[c2]] = math.log2(p12 / (p1 * p2))
    return mat


def top_trigrams(tri: Counter, n: int = 30) -> list[tuple]:
    return [("".join(t), c) for t, c in tri.most_common(n)]


def build_figure(chars: list[str], trans: np.ndarray, logo: np.ndarray,
                 uni: Counter, bi: Counter,
                 top_tri: list[tuple]) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Transition matrix  P(next | current)",
            "Log-odds surprise  log₂(observed / expected)",
            "Top 30 trigrams",
            "Unigram frequencies",
        ],
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    # ── transition matrix ─────────────────────────────────────────────────────
    fig.add_trace(go.Heatmap(
        z=trans, x=chars, y=chars,
        colorscale="Blues", showscale=True,
        colorbar=dict(x=0.44, len=0.45, title="P(next|curr)"),
        hovertemplate="curr=%{y}  next=%{x}<br>P=%{z:.3f}<extra></extra>",
    ), row=1, col=1)

    # ── log-odds ──────────────────────────────────────────────────────────────
    logo_clipped = np.where(np.isnan(logo), 0, np.clip(logo, -4, 4))
    fig.add_trace(go.Heatmap(
        z=logo_clipped, x=chars, y=chars,
        colorscale="RdBu", zmid=0, showscale=True,
        colorbar=dict(x=1.01, len=0.45, title="log₂ odds"),
        hovertemplate="curr=%{y}  next=%{x}<br>log-odds=%{z:.2f}<extra></extra>",
    ), row=1, col=2)

    # ── top trigrams bar ──────────────────────────────────────────────────────
    tri_labels = [t for t, _ in top_tri]
    tri_counts = [c for _, c in top_tri]
    fig.add_trace(go.Bar(
        x=tri_labels, y=tri_counts,
        marker_color="#5c6bc0",
        hovertemplate="%{x}: %{y:,}<extra></extra>",
        showlegend=False,
    ), row=2, col=1)

    # ── unigram bar ───────────────────────────────────────────────────────────
    sorted_chars = sorted(chars, key=lambda c: -uni.get(c, 0))
    fig.add_trace(go.Bar(
        x=sorted_chars,
        y=[uni.get(c, 0) for c in sorted_chars],
        marker_color="#26a69a",
        hovertemplate="%{x}: %{y:,}<extra></extra>",
        showlegend=False,
    ), row=2, col=2)

    fig.update_layout(
        title="Voynich EVA — Character N-gram Analysis",
        width=1200, height=960,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=60, t=100, b=60),
    )
    fig.update_xaxes(tickfont=dict(size=9))
    fig.update_yaxes(tickfont=dict(size=9))
    return fig


def print_summary(uni: Counter, bi: Counter, tri: Counter,
                  chars: list[str], logo: np.ndarray):
    total = sum(uni[c] for c in chars)
    print(f"\nCharacter statistics  (total={total:,}, {len(chars)} unique EVA chars)")
    print("  Unigrams (top 10):")
    for c, n in Counter({c: uni[c] for c in chars}).most_common(10):
        print(f"    {c!r}  {n:6,}  ({n/total:.1%})")

    # most over-represented bigrams
    idx = {c: i for i, c in enumerate(chars)}
    ranked = []
    for c1 in chars:
        for c2 in chars:
            v = logo[idx[c1], idx[c2]]
            if not math.isnan(v):
                ranked.append((v, c1, c2))
    ranked.sort(reverse=True)

    print("\n  Most over-represented bigrams (log-odds):")
    for v, c1, c2 in ranked[:10]:
        print(f"    {c1}{c2}  log-odds={v:+.2f}  raw={bi.get((c1,c2),0):,}")

    print("\n  Most under-represented bigrams:")
    for v, c1, c2 in ranked[-10:]:
        cnt = bi.get((c1, c2), 0)
        if cnt > 0:
            print(f"    {c1}{c2}  log-odds={v:+.2f}  raw={cnt:,}")

    print("\n  Top 20 trigrams:")
    for t, c in tri.most_common(20):
        print(f"    {''.join(t)}  {c:,}")


def main():
    print("Loading corpus…")
    words, _ = load()
    print(f"  {len(words):,} word tokens")

    uni, bi, tri = count_ngrams(words)
    # strip sentinels for heatmap (only EVA chars)
    chars = EVA
    trans = transition_matrix(uni, bi, chars)
    logo  = log_odds_matrix(uni, bi, chars)

    print_summary(uni, bi, tri, chars, logo)

    print("\nBuilding figure…")
    top_tri = top_trigrams(tri, n=30)
    fig = build_figure(chars, trans, logo, uni, bi, top_tri)
    out = "char_ngrams.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")

    # save tables
    rows = []
    idx = {c: i for i, c in enumerate(chars)}
    for c1 in chars:
        for c2 in chars:
            cnt = bi.get((c1, c2), 0)
            if cnt == 0:
                continue
            rows.append({
                "c1": c1, "c2": c2, "count": cnt,
                "prob_next_given_curr": float(trans[idx[c1], idx[c2]]),
                "log_odds": float(logo[idx[c1], idx[c2]]) if not math.isnan(logo[idx[c1], idx[c2]]) else None,
            })
    df = pd.DataFrame(rows).sort_values("count", ascending=False)
    df.to_csv(DATA / "char_bigrams.csv", index=False)

    tri_rows = [{"trigram": "".join(t), "count": c} for t, c in tri.most_common()]
    pd.DataFrame(tri_rows).to_csv(DATA / "char_trigrams.csv", index=False)
    print(f"  Saved data/char_bigrams.csv  ({len(rows):,} pairs)")
    print(f"  Saved data/char_trigrams.csv  ({len(tri_rows):,} trigrams)")


if __name__ == "__main__":
    main()
