"""
Hapax legomena and Zipf's law analysis for the Voynich Manuscript.

Studies:
  - Word frequency distribution vs Zipf's law prediction
  - Hapax ratio (words appearing only once) by section
  - Structural properties of hapax vs high-frequency words
    (word length, prefix type, character composition)
  - Heap's law: vocabulary growth rate as corpus grows

Usage:  python3 hapax_analysis.py
Output: hapax_analysis.html,  data/hapax_stats.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    # Build raw full-vocabulary frequency table (no min_count filter)
    raw_freq: Counter = Counter()
    for sent in sents:
        raw_freq.update(sent)
    # Derive per-word section from metadata (dominant section by token count)
    meta = pd.read_csv(DATA / "metadata.csv")
    sec_counts = meta.groupby(["word", "section"]).size().reset_index(name="n")
    dominant = (sec_counts.sort_values("n", ascending=False)
                .drop_duplicates("word")
                .set_index("word")["section"])
    raw_stats = pd.DataFrame(
        [{"word": w, "frequency": c} for w, c in raw_freq.items()]
    )
    raw_stats["primary_section"] = raw_stats["word"].map(dominant).fillna("Unknown")
    return sents, raw_stats


def zipf_fit(freq_rank: np.ndarray, freq_count: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit log(freq) ~ -s * log(rank) + const via least squares; return s and predicted."""
    log_rank  = np.log(freq_rank)
    log_freq  = np.log(freq_count)
    A = np.vstack([log_rank, np.ones_like(log_rank)]).T
    result = np.linalg.lstsq(A, log_freq, rcond=None)
    s, c = result[0]
    predicted = np.exp(c) * freq_rank ** s
    return float(-s), predicted


def heaps_curve(sents: list) -> tuple[np.ndarray, np.ndarray]:
    """Token count vs vocabulary size as we read through the corpus."""
    seen: set = set()
    tokens_x, vocab_y = [], []
    t = 0
    for sent in sents:
        for w in sent:
            t += 1
            seen.add(w)
        tokens_x.append(t)
        vocab_y.append(len(seen))
    return np.array(tokens_x), np.array(vocab_y)


def structural_comparison(stats: pd.DataFrame) -> pd.DataFrame:
    """Compare mean word-length and char composition between hapax and frequent words."""
    stats = stats.copy()
    stats["word_length"] = stats["word"].str.len()
    stats["tier"] = pd.cut(
        stats["frequency"],
        bins=[0, 1, 3, 10, 50, int(stats["frequency"].max()) + 1],
        labels=["hapax (1)", "rare (2-3)", "uncommon (4-10)",
                "common (11-50)", "frequent (51+)"],
    )
    return (
        stats.groupby("tier", observed=True)
        .agg(
            n_words=("word", "count"),
            mean_length=("word_length", "mean"),
            mean_freq=("frequency", "mean"),
        )
        .reset_index()
    )


def build_figure(stats: pd.DataFrame, freq_rank: np.ndarray, freq_count: np.ndarray,
                 zipf_pred: np.ndarray, tokens_x: np.ndarray, vocab_y: np.ndarray) -> go.Figure:

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Zipf's law — rank vs frequency (log-log)",
            "Heap's law — tokens vs vocabulary size",
            "Word-length distribution by frequency tier",
            "Hapax % by manuscript section",
        ],
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    # ── Zipf (log-log) ────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=freq_rank, y=freq_count, mode="markers",
        name="observed", marker=dict(color="#1565c0", size=3, opacity=0.5),
        hovertemplate="rank=%{x}  freq=%{y}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=freq_rank, y=zipf_pred, mode="lines",
        name="Zipf fit", line=dict(color="#e53935", dash="dash", width=1.5),
        hoverinfo="skip",
    ), row=1, col=1)

    # ── Heap's law ────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=tokens_x, y=vocab_y, mode="lines",
        name="vocabulary growth", line=dict(color="#43a047", width=2),
        hovertemplate="tokens=%{x:,}<br>vocab=%{y:,}<extra></extra>",
        showlegend=True,
    ), row=1, col=2)

    # ── word-length by tier ───────────────────────────────────────────────────
    stats_c = stats.copy()
    stats_c["word_length"] = stats_c["word"].str.len()
    stats_c["tier"] = pd.cut(
        stats_c["frequency"],
        bins=[0, 1, 3, 10, 50, int(stats_c["frequency"].max()) + 1],
        labels=["hapax", "rare", "uncommon", "common", "frequent"],
    )
    tier_order  = ["hapax", "rare", "uncommon", "common", "frequent"]
    tier_colors = ["#e53935", "#fb8c00", "#fdd835", "#43a047", "#1e88e5"]
    for tier, color in zip(tier_order, tier_colors):
        sub = stats_c[stats_c["tier"] == tier]["word_length"]
        if sub.empty:
            continue
        fig.add_trace(go.Box(
            y=sub, name=tier, marker_color=color, boxmean=True,
            hovertemplate=f"{tier}<br>length=%{{y}}<extra></extra>",
            showlegend=True,
        ), row=2, col=1)

    # ── hapax % by section ────────────────────────────────────────────────────
    sec_hapax = (
        stats.groupby("primary_section")
        .apply(lambda g: pd.Series({
            "hapax_pct": (g["frequency"] == 1).mean() * 100,
            "n_words":   len(g),
        }))
        .reset_index()
        .sort_values("hapax_pct", ascending=False)
    )
    fig.add_trace(go.Bar(
        x=sec_hapax["primary_section"],
        y=sec_hapax["hapax_pct"],
        marker_color="#7b1fa2",
        hovertemplate="%{x}: %{y:.1f}%  (n=%{customdata})<extra></extra>",
        customdata=sec_hapax["n_words"],
        name="hapax %",
        showlegend=False,
    ), row=2, col=2)

    fig.update_xaxes(type="log", title_text="rank", row=1, col=1)
    fig.update_yaxes(type="log", title_text="frequency", row=1, col=1)
    fig.update_xaxes(title_text="tokens", row=1, col=2)
    fig.update_yaxes(title_text="unique types", row=1, col=2)
    fig.update_yaxes(title_text="word length (chars)", row=2, col=1)
    fig.update_yaxes(title_text="hapax %", row=2, col=2)

    fig.update_layout(
        title="Voynich Manuscript — Hapax Legomena & Frequency Distribution",
        width=1200, height=900,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=40, t=100, b=60),
    )
    return fig


def print_summary(stats: pd.DataFrame, zipf_s: float,
                  tokens_x: np.ndarray, vocab_y: np.ndarray):
    n_types  = len(stats)
    n_tokens = stats["frequency"].sum()
    hapax    = (stats["frequency"] == 1).sum()
    dis      = (stats["frequency"] == 2).sum()

    print(f"\nFrequency statistics")
    print(f"  Types (unique words) : {n_types:,}")
    print(f"  Tokens               : {n_tokens:,}")
    print(f"  Type/token ratio     : {n_types/n_tokens:.4f}")
    print(f"  Hapax legomena (f=1) : {hapax:,}  ({hapax/n_types:.1%} of types, "
          f"{hapax/n_tokens:.1%} of tokens)")
    print(f"  Dis legomena  (f=2)  : {dis:,}  ({dis/n_types:.1%} of types)")
    print(f"\n  Zipf exponent (fitted s): {zipf_s:.3f}  "
          f"[natural language ~1.0, random text ~0.5]")

    # Heap's exponent: log(V) ~ β*log(T) + const
    log_t = np.log(tokens_x[10:])
    log_v = np.log(vocab_y[10:])
    A = np.vstack([log_t, np.ones_like(log_t)]).T
    beta = np.linalg.lstsq(A, log_v, rcond=None)[0][0]
    print(f"  Heap's β exponent     : {beta:.3f}  "
          f"[natural language 0.4–0.6]")

    print(f"\n  Hapax % by section:")
    sec = stats.groupby("primary_section").apply(
        lambda g: pd.Series({
            "hapax_pct": (g["frequency"] == 1).mean() * 100,
            "n_words":   len(g),
        })
    ).reset_index().sort_values("hapax_pct", ascending=False)
    for _, r in sec.iterrows():
        print(f"    {r['primary_section']:<18}  {r['hapax_pct']:.1f}%  "
              f"({int(r['n_words'])} words)")

    print(f"\n  Top 20 most frequent words:")
    for _, r in stats.nlargest(20, "frequency").iterrows():
        print(f"    {r['word']:<18}  freq={int(r['frequency']):5d}")


def main():
    print("Loading data…")
    sents, stats = load()

    freq_count = stats["frequency"].values.astype(float)
    freq_rank  = stats["frequency"].rank(ascending=False, method="first").values
    sort_idx   = np.argsort(freq_rank)
    freq_rank  = freq_rank[sort_idx]
    freq_count = freq_count[sort_idx]

    zipf_s, zipf_pred = zipf_fit(freq_rank, freq_count)
    tokens_x, vocab_y = heaps_curve(sents)

    print_summary(stats, zipf_s, tokens_x, vocab_y)

    # save
    stats_out = stats[["word", "frequency", "primary_section"]].copy()
    stats_out["word_length"] = stats_out["word"].str.len()
    stats_out["is_hapax"] = stats_out["frequency"] == 1
    stats_out.to_csv(DATA / "hapax_stats.csv", index=False)
    print(f"\nSaved data/hapax_stats.csv")

    print("Building figure…")
    fig = build_figure(stats, freq_rank, freq_count, zipf_pred, tokens_x, vocab_y)
    out = "hapax_analysis.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
