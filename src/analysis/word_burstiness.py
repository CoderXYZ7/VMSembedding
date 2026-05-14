"""
Word burstiness analysis for the Voynich Manuscript.

Burstiness (Goh & Barabasi 2008) measures whether word occurrences are
clustered in time (bursty) or spread uniformly (regular).

  B = (σ - μ) / (σ + μ)

where σ, μ are std and mean of inter-event times (token gaps between
consecutive occurrences).  B ∈ [-1, 1]:
  B  ≈  1  →  perfectly bursty (topic-concentrated content words)
  B  ≈  0  →  random Poisson (no positional preference)
  B  ≈ -1  →  perfectly regular (function words sprinkled uniformly)

Memory coefficient M = Pearson correlation between consecutive inter-event
times (τ_i, τ_{i+1}).  M > 0 → long runs of short gaps (tight clusters);
M < 0 → gaps alternate short-long.

Also computes:
  - Folio-level concentration: Gini coefficient of per-folio occurrence counts
  - Section-level burstiness (same metric within each section's token stream)
  - Scatter: burstiness B vs frequency (do frequent words become more regular?)

Output: word_burstiness.html   data/word_burstiness.csv
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA     = Path("data")
MIN_OCC  = 10    # minimum occurrences to compute burstiness reliably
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


def token_positions(sents: list) -> dict[str, list[int]]:
    """Global token-stream position of every occurrence of each word."""
    pos: dict[str, list[int]] = defaultdict(list)
    t = 0
    for sent in sents:
        for w in sent:
            pos[w].append(t)
            t += 1
    return pos


def burstiness(iet: list[float]) -> float:
    """B = (σ-μ)/(σ+μ) from a list of inter-event times."""
    if len(iet) < 2:
        return float("nan")
    mu = float(np.mean(iet))
    sigma = float(np.std(iet, ddof=1))
    if mu + sigma == 0:
        return float("nan")
    return (sigma - mu) / (sigma + mu)


def memory_coeff(iet: list[float]) -> float:
    """Pearson r between consecutive IETs."""
    if len(iet) < 3:
        return float("nan")
    a = np.array(iet[:-1], dtype=float)
    b = np.array(iet[1:],  dtype=float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def gini(counts: list[int]) -> float:
    """Gini coefficient of folio count distribution."""
    if not counts or sum(counts) == 0:
        return float("nan")
    a = sorted(counts)
    n = len(a)
    total = sum(a)
    cumsum = 0
    for i, v in enumerate(a, 1):
        cumsum += v * (2 * i - n - 1)
    return cumsum / (n * total)


def section_positions(sents: list, meta: pd.DataFrame
                      ) -> dict[str, dict[str, list[int]]]:
    """Per-section token positions for each word."""
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    result: dict[str, dict[str, list[int]]] = {s: defaultdict(list) for s in SECTIONS}
    sec_t: dict[str, int] = {s: 0 for s in SECTIONS}
    for i, sent in enumerate(sents):
        sec = line_sec.get(i, "Unknown")
        if sec not in result:
            continue
        for w in sent:
            result[sec][w].append(sec_t[sec])
            sec_t[sec] += 1
    return result


def folio_word_counts(sents: list, meta: pd.DataFrame
                      ) -> dict[str, dict[str, int]]:
    """word → {folio: count}."""
    line_fol = (meta.drop_duplicates("line_idx")
                .set_index("line_idx")["folio"].to_dict())
    folio_set = sorted(set(line_fol.values()))
    result: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for i, sent in enumerate(sents):
        fol = line_fol.get(i, "?")
        for w in sent:
            result[w][fol] += 1
    return dict(result), folio_set


def build_figure(df: pd.DataFrame, sec_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Burstiness B vs word frequency",
            "Memory coefficient M vs burstiness B",
            "Top-30 most bursty words",
            "Top-30 most regular (anti-bursty) words",
            "Folio concentration (Gini) vs burstiness",
            "Per-section mean burstiness",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.10,
    )

    # ── B vs frequency scatter ────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["frequency"], y=df["burstiness"],
        mode="markers",
        text=df["word"],
        marker=dict(size=5, opacity=0.6, color="#1565c0"),
        hovertemplate="%{text}: freq=%{x}  B=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#aaa", row=1, col=1)

    # ── M vs B scatter ───────────────────────────────────────────────────────
    valid = df.dropna(subset=["memory"])
    fig.add_trace(go.Scatter(
        x=valid["burstiness"], y=valid["memory"],
        mode="markers",
        text=valid["word"],
        marker=dict(size=5, opacity=0.6, color="#e53935"),
        hovertemplate="%{text}: B=%{x:.3f}  M=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=1, col=2)
    fig.add_hline(y=0, line_dash="dot", line_color="#aaa", row=1, col=2)
    fig.add_vline(x=0, line_dash="dot", line_color="#aaa", row=1, col=2)

    # ── top bursty ───────────────────────────────────────────────────────────
    bursty = df.nlargest(30, "burstiness")
    fig.add_trace(go.Bar(
        x=bursty["word"], y=bursty["burstiness"],
        marker_color="#e53935",
        showlegend=False,
        hovertemplate="%{x}: B=%{y:.3f}<extra></extra>",
    ), row=2, col=1)

    # ── top regular ──────────────────────────────────────────────────────────
    regular = df.nsmallest(30, "burstiness")
    fig.add_trace(go.Bar(
        x=regular["word"], y=regular["burstiness"],
        marker_color="#2e7d32",
        showlegend=False,
        hovertemplate="%{x}: B=%{y:.3f}<extra></extra>",
    ), row=2, col=2)

    # ── Gini vs B scatter ────────────────────────────────────────────────────
    valid_g = df.dropna(subset=["gini"])
    fig.add_trace(go.Scatter(
        x=valid_g["burstiness"], y=valid_g["gini"],
        mode="markers",
        text=valid_g["word"],
        marker=dict(size=5, opacity=0.6, color="#6a1b9a"),
        hovertemplate="%{text}: B=%{x:.3f}  Gini=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=3, col=1)

    # ── per-section mean B ───────────────────────────────────────────────────
    sec_sorted = sec_df.sort_values("mean_B", ascending=False)
    fig.add_trace(go.Bar(
        x=sec_sorted["section"], y=sec_sorted["mean_B"],
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in sec_sorted["section"]],
        showlegend=False,
        hovertemplate="%{x}: mean B=%{y:.3f}<extra></extra>",
    ), row=3, col=2)
    fig.add_hline(y=0, line_dash="dot", line_color="#aaa", row=3, col=2)

    fig.update_layout(
        title="Word burstiness analysis — Voynich token stream (Goh & Barabasi 2008)",
        width=1500, height=1050,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
    )
    fig.update_xaxes(type="log",  title_text="frequency (log)", row=1, col=1)
    fig.update_yaxes(title_text="burstiness B", row=1, col=1)
    fig.update_xaxes(title_text="burstiness B", row=1, col=2)
    fig.update_yaxes(title_text="memory M",     row=1, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=2, col=1)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=2, col=2)
    fig.update_yaxes(title_text="burstiness B", row=2, col=1)
    fig.update_yaxes(title_text="burstiness B", row=2, col=2)
    fig.update_xaxes(title_text="burstiness B",           row=3, col=1)
    fig.update_yaxes(title_text="Gini coefficient",       row=3, col=1)
    fig.update_yaxes(title_text="mean burstiness B",      row=3, col=2)
    return fig


def main():
    print("Loading data…")
    sents, meta = load()

    print("Building global token positions…")
    pos = token_positions(sents)
    total_tokens = sum(len(v) for v in pos.values())
    print(f"  {total_tokens:,} tokens  {len(pos):,} types")

    print("Computing burstiness and memory…")
    fol_counts, folio_set = folio_word_counts(sents, meta)
    rows = []
    for w, positions in pos.items():
        if len(positions) < MIN_OCC:
            continue
        iet = [positions[i+1] - positions[i] for i in range(len(positions)-1)]
        B = burstiness(iet)
        M = memory_coeff(iet)
        counts_vec = [fol_counts[w].get(f, 0) for f in folio_set]
        G = gini(counts_vec)
        rows.append({
            "word":      w,
            "frequency": len(positions),
            "burstiness":B,
            "memory":    M,
            "gini":      G,
            "mean_iet":  float(np.mean(iet)),
            "std_iet":   float(np.std(iet, ddof=1)) if len(iet) > 1 else float("nan"),
        })
    df = pd.DataFrame(rows).sort_values("burstiness", ascending=False)
    print(f"  {len(df)} words with freq≥{MIN_OCC}")

    print("\nMost bursty words (topic-concentrated):")
    for _, r in df.head(10).iterrows():
        print(f"  {r['word']:<14} B={r['burstiness']:.3f}  freq={r['frequency']}")
    print("\nMost regular words (function-word candidates):")
    for _, r in df.tail(10).iterrows():
        print(f"  {r['word']:<14} B={r['burstiness']:.3f}  freq={r['frequency']}")

    # per-section burstiness
    print("\nPer-section burstiness…")
    sec_pos = section_positions(sents, meta)
    sec_rows = []
    for sec, word_pos in sec_pos.items():
        Bs = []
        for w, positions in word_pos.items():
            if len(positions) < 5:
                continue
            iet = [positions[i+1] - positions[i] for i in range(len(positions)-1)]
            b = burstiness(iet)
            if not math.isnan(b):
                Bs.append(b)
        if Bs:
            mean_B = float(np.mean(Bs))
            sec_rows.append({"section": sec, "mean_B": mean_B, "n_words": len(Bs)})
            print(f"  {sec:<18}: mean B={mean_B:.3f}  ({len(Bs)} words)")
    sec_df = pd.DataFrame(sec_rows)

    df.to_csv(DATA / "word_burstiness.csv", index=False)
    print(f"\nSaved → {DATA / 'word_burstiness.csv'}")

    print("Building figure…")
    fig = build_figure(df, sec_df)
    out = "word_burstiness.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
