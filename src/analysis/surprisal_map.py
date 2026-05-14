"""
Per-line and per-folio surprisal map for the Voynich Manuscript.

Uses the Kneser-Ney bigram LM (already built in lm_perplexity.py) to compute
per-token surprisal -log₂ P(w | w_{t-1}) for every word in the corpus.

Aggregates to:
  1. Per-line mean surprisal and std (which lines are most/least "typical"?)
  2. Per-folio mean surprisal heatmap ordered along the manuscript
  3. Surprisal trajectory: running 10-line mean across the manuscript
  4. Per-section surprisal distribution (box plots)
  5. High-surprisal word clouds (which words cause the most surprise?)
  6. Correlation: surprisal vs entropy (are high-surprisal lines also high-entropy?)

Output: surprisal_map.html   data/line_surprisal.csv
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA     = Path("data")
D        = 0.75   # Kneser-Ney discount
MIN_FREQ = 2      # minimum unigram count to keep in model
SECTIONS = ["Herbal", "Balneological", "Stars", "Zodiac",
            "Cosmological", "Text-only"]
SECTION_COLORS = {
    "Herbal":        "#2e7d32",
    "Balneological": "#1565c0",
    "Stars":         "#f57f17",
    "Zodiac":        "#6a1b9a",
    "Cosmological":  "#880e4f",
    "Text-only":     "#00838f",
    "Unknown":       "#78909c",
}


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    return sents, meta


def build_kn_model(sents: list) -> dict:
    """Build Kneser-Ney smoothed bigram model."""
    bigram_cnt: Counter = Counter()
    unigram_cnt: Counter = Counter()
    right_ctx: dict[str, set] = defaultdict(set)
    left_ctx: dict[str, set] = defaultdict(set)

    for sent in sents:
        unigram_cnt.update(sent)
        for a, b in zip(sent, sent[1:]):
            bigram_cnt[(a, b)] += 1
            right_ctx[a].add(b)
            left_ctx[b].add(a)

    V = len([w for w, c in unigram_cnt.items() if c >= MIN_FREQ])
    total = sum(unigram_cnt.values())

    # KN unigram: P_KN(w) ∝ |{v : (v,w) ∈ bigrams}|
    kn_num = {w: len(left_ctx[w]) for w in unigram_cnt}
    kn_total = sum(kn_num.values())
    kn_unigram = {w: max(v, 1) / max(kn_total, 1)
                  for w, v in kn_num.items()}

    return {
        "bigram_cnt":  bigram_cnt,
        "unigram_cnt": unigram_cnt,
        "right_ctx":   right_ctx,
        "kn_unigram":  kn_unigram,
        "D":           D,
        "V":           V,
    }


def kn_prob(prev: str, word: str, lm: dict) -> float:
    bc = lm["bigram_cnt"].get((prev, word), 0)
    uc = lm["unigram_cnt"].get(prev, 0)
    n_right = len(lm["right_ctx"].get(prev, set()))
    if uc == 0:
        return lm["kn_unigram"].get(word, 1.0 / lm["V"])
    disc = max(bc - lm["D"], 0) / uc
    backoff = (lm["D"] * n_right) / uc
    lower = lm["kn_unigram"].get(word, 1.0 / lm["V"])
    return disc + backoff * lower


def line_surprisal(sents: list, lm: dict) -> list[dict]:
    rows = []
    for i, sent in enumerate(sents):
        if len(sent) < 2:
            continue
        s_vals = []
        for j in range(1, len(sent)):
            p = kn_prob(sent[j-1], sent[j], lm)
            s_vals.append(-math.log2(max(p, 1e-15)))
        rows.append({
            "line_idx":       i,
            "mean_surprisal": float(np.mean(s_vals)),
            "std_surprisal":  float(np.std(s_vals)),
            "n_tokens":       len(sent),
            "max_surprisal":  float(np.max(s_vals)),
        })
    return rows


def word_surprisal_dist(sents: list, lm: dict) -> Counter:
    """Sum of surprisal per word across all occurrences."""
    word_s: dict[str, list] = defaultdict(list)
    for sent in sents:
        for j in range(1, len(sent)):
            p = kn_prob(sent[j-1], sent[j], lm)
            s = -math.log2(max(p, 1e-15))
            word_s[sent[j]].append(s)
    return {w: float(np.mean(v)) for w, v in word_s.items() if len(v) >= 5}


def build_figure(df: pd.DataFrame, meta: pd.DataFrame,
                 word_s: dict) -> go.Figure:

    line_fol = (meta.drop_duplicates("line_idx")
                .set_index("line_idx")["folio"].to_dict())
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())

    df["folio"]   = df["line_idx"].map(line_fol).fillna("?")
    df["section"] = df["line_idx"].map(line_sec).fillna("Unknown")

    # folio mean surprisal
    fol_mean = df.groupby("folio")["mean_surprisal"].mean().reset_index()
    fol_mean = fol_mean.sort_values("folio")
    fol_secs  = [line_sec.get(
        df[df["folio"] == f]["line_idx"].iloc[0], "Unknown")
        for f in fol_mean["folio"]]

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Per-folio mean surprisal (bigram KN model)",
            "Surprisal trajectory: 10-line rolling mean",
            "Per-section surprisal distribution",
            "Top-30 highest mean-surprisal words",
            "Top-30 lowest mean-surprisal words (most predictable)",
            "Per-line surprisal vs entropy (n_token-weighted)",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.10,
    )

    # ── per-folio bar ────────────────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=fol_mean["folio"],
        y=fol_mean["mean_surprisal"],
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in fol_secs],
        showlegend=False,
        hovertemplate="%{x}: S=%{y:.3f}<extra></extra>",
    ), row=1, col=1)

    # ── trajectory ──────────────────────────────────────────────────────────
    roll = pd.Series(df["mean_surprisal"].values).rolling(10, min_periods=1).mean()
    fig.add_trace(go.Scatter(
        x=list(range(len(roll))), y=roll,
        mode="lines", line=dict(color="#1565c0", width=1.5),
        showlegend=False,
        hovertemplate="line %{x}: S=%{y:.3f}<extra></extra>",
    ), row=1, col=2)

    # ── per-section box plots ────────────────────────────────────────────────
    for sec in SECTIONS:
        mask = df["section"] == sec
        if not mask.any():
            continue
        fig.add_trace(go.Box(
            y=df[mask]["mean_surprisal"],
            name=sec,
            marker_color=SECTION_COLORS.get(sec, "#aaa"),
            showlegend=False,
            hovertemplate=f"{sec}: %{{y:.3f}}<extra></extra>",
        ), row=2, col=1)

    # ── highest surprisal words ───────────────────────────────────────────────
    ws_sorted = sorted(word_s.items(), key=lambda x: -x[1])
    top30_high = ws_sorted[:30]
    fig.add_trace(go.Bar(
        x=[w for w, _ in top30_high],
        y=[s for _, s in top30_high],
        marker_color="#e53935",
        showlegend=False,
        hovertemplate="%{x}: S=%{y:.3f}<extra></extra>",
    ), row=2, col=2)

    # ── lowest surprisal words ────────────────────────────────────────────────
    top30_low = ws_sorted[-30:][::-1]
    fig.add_trace(go.Bar(
        x=[w for w, _ in top30_low],
        y=[s for _, s in top30_low],
        marker_color="#2e7d32",
        showlegend=False,
        hovertemplate="%{x}: S=%{y:.3f}<extra></extra>",
    ), row=3, col=1)

    # ── surprisal vs # tokens scatter ────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["n_tokens"], y=df["mean_surprisal"],
        mode="markers",
        marker=dict(
            size=3, opacity=0.4,
            color=[SECTION_COLORS.get(s, "#aaa") for s in df["section"]],
        ),
        showlegend=False,
        hovertemplate="line %{x} tokens: S=%{y:.3f}<extra></extra>",
    ), row=3, col=2)

    fig.update_layout(
        title="Per-line/folio bigram surprisal (Kneser-Ney LM) — Voynich Manuscript",
        width=1500, height=1100,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
    )
    fig.update_xaxes(tickfont=dict(size=6), tickangle=90, row=1, col=1)
    fig.update_yaxes(title_text="mean surprisal (bits)", row=1, col=1)
    fig.update_xaxes(title_text="line index",            row=1, col=2)
    fig.update_yaxes(title_text="surprisal (bits)",      row=1, col=2)
    fig.update_yaxes(title_text="surprisal (bits)",      row=2, col=1)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=2, col=2)
    fig.update_yaxes(title_text="mean surprisal (bits)", row=2, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=3, col=1)
    fig.update_yaxes(title_text="mean surprisal (bits)", row=3, col=1)
    fig.update_xaxes(title_text="line length (tokens)",  row=3, col=2)
    fig.update_yaxes(title_text="mean surprisal (bits)", row=3, col=2)
    return fig


def main():
    print("Loading data…")
    sents, meta = load()

    print("Building Kneser-Ney bigram model…")
    lm = build_kn_model(sents)
    print(f"  V={lm['V']}  bigrams={len(lm['bigram_cnt']):,}")

    print("Computing per-line surprisal…")
    rows = line_surprisal(sents, lm)
    df = pd.DataFrame(rows)
    print(f"  {len(df)} lines  "
          f"mean S={df['mean_surprisal'].mean():.3f}  "
          f"std={df['mean_surprisal'].std():.3f}")

    # per-section summary
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    df["section"] = df["line_idx"].map(line_sec).fillna("Unknown")
    print("\nPer-section mean surprisal:")
    for sec, grp in df.groupby("section"):
        print(f"  {sec:<18}: S={grp['mean_surprisal'].mean():.3f}  "
              f"(n={len(grp)})")

    print("\nComputing per-word mean surprisal…")
    word_s = word_surprisal_dist(sents, lm)
    high5 = sorted(word_s.items(), key=lambda x: -x[1])[:5]
    low5  = sorted(word_s.items(), key=lambda x:  x[1])[:5]
    print("  Most surprising:", "  ".join(f"{w}({s:.2f})" for w,s in high5))
    print("  Most expected:  ", "  ".join(f"{w}({s:.2f})" for w,s in low5))

    df.drop(columns=["section"]).to_csv(DATA / "line_surprisal.csv", index=False)
    print(f"\nSaved → {DATA / 'line_surprisal.csv'}")

    print("Building figure…")
    fig = build_figure(df, meta, word_s)
    out = "surprisal_map.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
