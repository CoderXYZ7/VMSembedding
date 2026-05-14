"""
Per-folio vocabulary richness profiling for the Voynich Manuscript.

Computes lexical richness metrics for each folio independently, revealing
variation in "register" or "scribal hand" across the manuscript:

  1. Type/Token Ratio (TTR) — unique word types / total tokens per folio
  2. MSTTR-50 — mean TTR over non-overlapping 50-token windows (reduces
     length bias; only for folios with ≥50 tokens)
  3. Hapax rate — fraction of word types that appear exactly once in the folio
  4. Mean word length — character count per token
  5. Shannon entropy of word distribution — bits per token
  6. Yule's K — vocabulary richness constant robust to sample size
  7. Section label for each folio (dominant section by token count)

Outputs scatter matrix of all metrics, folio-order trend lines, and a
sortable table of folio richness scores.

Output: folio_richness.html   data/folio_richness.csv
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
WINDOW = 50      # MSTTR window size
MIN_TOKENS = 10  # minimum tokens to include a folio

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
    meta = pd.read_csv(DATA / "metadata.csv")
    return meta


def yule_k(counter: Counter) -> float:
    """Yule's K characteristic: 10^4 * (sum_i i^2*V(i,N) - N) / N^2
    where V(i,N) = number of types occurring exactly i times."""
    N = sum(counter.values())
    if N < 2:
        return float("nan")
    freq_of_freq = Counter(counter.values())
    m2 = sum(i * i * v for i, v in freq_of_freq.items())
    return 1e4 * (m2 - N) / (N * N)


def shannon_entropy(counter: Counter) -> float:
    N = sum(counter.values())
    if N == 0:
        return 0.0
    return float(-sum((c / N) * math.log2(c / N) for c in counter.values() if c > 0))


def msttr(tokens: list, window: int = WINDOW) -> float:
    """Mean Segmental TTR over non-overlapping windows."""
    ttrs = []
    for start in range(0, len(tokens) - window + 1, window):
        seg = tokens[start:start + window]
        ttrs.append(len(set(seg)) / window)
    return float(np.mean(ttrs)) if ttrs else float("nan")


def compute_folio_richness(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for folio, grp in meta.groupby("folio"):
        tokens = grp["word"].dropna().tolist()
        if len(tokens) < MIN_TOKENS:
            continue
        cnt = Counter(tokens)
        N = len(tokens)
        V = len(cnt)
        hapax = sum(1 for c in cnt.values() if c == 1)

        # dominant section
        sec_cnt = grp["section"].value_counts()
        section = sec_cnt.index[0] if len(sec_cnt) else "Unknown"

        rows.append({
            "folio":        folio,
            "section":      section,
            "n_tokens":     N,
            "n_types":      V,
            "ttr":          V / N,
            "msttr":        msttr(tokens),
            "hapax_rate":   hapax / V if V else 0,
            "mean_len":     float(np.mean([len(w) for w in tokens])),
            "entropy":      shannon_entropy(cnt),
            "yule_k":       yule_k(cnt),
        })
    return pd.DataFrame(rows)


def build_figure(df: pd.DataFrame) -> go.Figure:
    metrics = ["ttr", "msttr", "hapax_rate", "mean_len", "entropy", "yule_k"]
    metric_labels = {
        "ttr":       "Type/Token Ratio",
        "msttr":     f"MSTTR-{WINDOW}",
        "hapax_rate":"Hapax rate (in-folio)",
        "mean_len":  "Mean word length",
        "entropy":   "Shannon entropy (bits)",
        "yule_k":    "Yule's K",
    }

    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=(
            [metric_labels[m] + " across folios" for m in metrics[:6]]
            + ["TTR vs Entropy", "Hapax rate vs TTR", "Folio size distribution"]
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    positions = [(1,1),(1,2),(1,3),(2,1),(2,2),(2,3)]

    for (r, c), metric in zip(positions, metrics):
        for sec in sorted(df["section"].unique()):
            sub = df[df["section"] == sec].sort_values("folio")
            fig.add_trace(go.Scatter(
                x=sub["folio"], y=sub[metric],
                mode="markers",
                name=sec,
                legendgroup=sec,
                showlegend=(r == 1 and c == 1),
                marker=dict(color=SECTION_COLORS.get(sec, "#aaa"),
                            size=6, opacity=0.8),
                hovertemplate=f"%{{x}}: {metric}=%{{y:.3f}}<extra>{sec}</extra>",
            ), row=r, col=c)
        # rolling mean
        sorted_df = df.sort_values("folio")
        roll = sorted_df[metric].rolling(5, center=True, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=sorted_df["folio"], y=roll,
            mode="lines",
            line=dict(color="#263238", width=1.5, dash="dot"),
            showlegend=False,
            hoverinfo="skip",
        ), row=r, col=c)

    # scatter: TTR vs entropy
    fig.add_trace(go.Scatter(
        x=df["ttr"], y=df["entropy"],
        mode="markers",
        marker=dict(color=[SECTION_COLORS.get(s, "#aaa") for s in df["section"]],
                    size=5, opacity=0.7),
        text=df["folio"],
        hovertemplate="%{text}: TTR=%{x:.3f}  H=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=3, col=1)

    # scatter: hapax vs TTR
    fig.add_trace(go.Scatter(
        x=df["ttr"], y=df["hapax_rate"],
        mode="markers",
        marker=dict(color=[SECTION_COLORS.get(s, "#aaa") for s in df["section"]],
                    size=5, opacity=0.7),
        text=df["folio"],
        hovertemplate="%{text}: TTR=%{x:.3f}  hapax=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=3, col=2)

    # folio size histogram
    fig.add_trace(go.Histogram(
        x=df["n_tokens"], nbinsx=25,
        marker_color="#1565c0",
        showlegend=False,
        hovertemplate="n_tokens=%{x}: %{y} folios<extra></extra>",
    ), row=3, col=3)

    fig.update_layout(
        title="Per-folio vocabulary richness profiling",
        width=1500, height=950,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        legend=dict(orientation="v", x=1.01),
    )
    fig.update_xaxes(tickfont=dict(size=7), tickangle=45)
    fig.update_xaxes(title_text="TTR", row=3, col=1)
    fig.update_yaxes(title_text="Entropy (bits)", row=3, col=1)
    fig.update_xaxes(title_text="TTR", row=3, col=2)
    fig.update_yaxes(title_text="Hapax rate", row=3, col=2)
    fig.update_xaxes(title_text="tokens per folio", row=3, col=3)
    return fig


def main():
    print("Loading data…")
    meta = load()

    print("Computing per-folio richness metrics…")
    df = compute_folio_richness(meta)
    print(f"  {len(df)} folios (≥{MIN_TOKENS} tokens)")

    for metric in ["ttr", "msttr", "hapax_rate", "mean_len", "entropy", "yule_k"]:
        m = df[metric].dropna()
        print(f"  {metric:<12}  mean={m.mean():.3f}  std={m.std():.3f}  "
              f"range={m.min():.3f}–{m.max():.3f}")

    print("\nPer-section mean TTR:")
    for sec, g in df.groupby("section"):
        print(f"  {sec:<16}  TTR={g['ttr'].mean():.3f}  "
              f"hapax={g['hapax_rate'].mean():.3f}  "
              f"H={g['entropy'].mean():.3f}")

    print("\nTop 5 richest folios (TTR):")
    for _, r in df.nlargest(5, "ttr").iterrows():
        print(f"  {r.folio}  TTR={r.ttr:.3f}  tokens={r.n_tokens}  sec={r.section}")

    print("\nTop 5 most repetitive folios (lowest TTR):")
    for _, r in df.nsmallest(5, "ttr").iterrows():
        print(f"  {r.folio}  TTR={r.ttr:.3f}  tokens={r.n_tokens}  sec={r.section}")

    df.to_csv(DATA / "folio_richness.csv", index=False)
    print(f"\nSaved → {DATA / 'folio_richness.csv'}")

    print("Building figure…")
    fig = build_figure(df)
    out = "folio_richness.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
