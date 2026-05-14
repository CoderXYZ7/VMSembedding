"""
Position-conditioned bigram analysis for Voynich lines.

Each line is split into thirds (beginning / middle / end).  Bigram
frequencies are counted separately per zone, then compared via a
log-likelihood ratio (G²) to detect bigrams that are strongly preferred
or avoided at specific line positions.

Outputs:
  - Console: top over/under-represented bigrams per zone
  - data/positional_bigrams.csv — zone × bigram × count × G² score
  - positional_bigrams.html — stacked bar chart of top bigrams per zone

Usage:  python3 positional_bigrams.py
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
ZONES = ["beginning", "middle", "end"]
ZONE_COLORS = {"beginning": "#4caf50", "middle": "#1565c0", "end": "#e53935"}


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    return [s for s in sents if len(s) >= 2]


def zone_of(i: int, n: int) -> str:
    """Which third of the line position i falls in (line length n)."""
    third = n / 3
    if i < third:
        return "beginning"
    if i < 2 * third:
        return "middle"
    return "end"


def count_positional_bigrams(sents: list) -> dict[str, Counter]:
    counts: dict[str, Counter] = {z: Counter() for z in ZONES}
    for sent in sents:
        n = len(sent)
        for i in range(n - 1):
            z = zone_of(i, n)
            counts[z][sent[i], sent[i + 1]] += 1
    return counts


def g_squared(obs: float, exp: float) -> float:
    """G² = 2 * obs * log(obs / exp), signed by (obs > exp)."""
    if obs == 0 or exp == 0:
        return 0.0
    val = 2 * obs * math.log(obs / exp)
    return val if obs > exp else -val


def score_bigrams(zone_counts: dict[str, Counter], top_n: int = 30
                  ) -> pd.DataFrame:
    """
    For each bigram, compute expected count per zone under the null
    (proportional to zone total), then score with G².
    """
    totals = {z: sum(zone_counts[z].values()) for z in ZONES}
    grand  = sum(totals.values())

    # all bigrams seen in any zone
    all_bigrams: set = set()
    for c in zone_counts.values():
        all_bigrams.update(c.keys())

    rows = []
    for bg in all_bigrams:
        bg_total = sum(zone_counts[z].get(bg, 0) for z in ZONES)
        if bg_total < 5:          # skip sparse pairs
            continue
        for z in ZONES:
            obs = zone_counts[z].get(bg, 0)
            exp = bg_total * totals[z] / grand
            g2  = g_squared(obs, exp)
            rows.append({
                "zone":    z,
                "w1":      bg[0],
                "w2":      bg[1],
                "bigram":  f"{bg[0]} {bg[1]}",
                "count":   obs,
                "expected": round(exp, 2),
                "g2":      round(g2, 3),
            })

    return pd.DataFrame(rows)


def build_figure(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[f"{z.capitalize()} zone — top over-represented bigrams"
                        for z in ZONES],
        horizontal_spacing=0.08,
    )

    for col, z in enumerate(ZONES, start=1):
        sub = df[df["zone"] == z].nlargest(20, "g2")
        fig.add_trace(go.Bar(
            x=sub["g2"],
            y=sub["bigram"],
            orientation="h",
            marker_color=ZONE_COLORS[z],
            hovertemplate=(
                "%{y}<br>G²=%{x:.1f}<br>count=%{customdata[0]}"
                "  exp=%{customdata[1]}<extra></extra>"
            ),
            customdata=list(zip(sub["count"], sub["expected"])),
            showlegend=False,
        ), row=1, col=col)

    fig.update_layout(
        title="Voynich positional bigrams — G² enrichment by line zone",
        width=1300, height=700,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=120, r=40, t=100, b=60),
    )
    fig.update_xaxes(title_text="G² score (positive = over-represented)", tickfont=dict(size=9))
    fig.update_yaxes(tickfont=dict(size=9))
    return fig


def print_summary(df: pd.DataFrame):
    print("\nTop positional bigram enrichments (G² ≥ 5):")
    for z in ZONES:
        sub = df[df["zone"] == z].nlargest(12, "g2")
        sub = sub[sub["g2"] >= 5]
        print(f"\n  {z.upper()} zone:")
        for _, r in sub.iterrows():
            print(f"    {r['bigram']:<22}  obs={int(r['count']):4d}  "
                  f"exp={r['expected']:6.1f}  G²={r['g2']:7.1f}")

    print("\nTop positional bigram avoidances (G² ≤ -5):")
    for z in ZONES:
        sub = df[df["zone"] == z].nsmallest(8, "g2")
        sub = sub[sub["g2"] <= -5]
        print(f"\n  {z.upper()} zone:")
        for _, r in sub.iterrows():
            print(f"    {r['bigram']:<22}  obs={int(r['count']):4d}  "
                  f"exp={r['expected']:6.1f}  G²={r['g2']:7.1f}")


def main():
    print("Loading sentences…")
    sents = load()
    print(f"  {len(sents):,} lines  (≥2 tokens)")

    print("Counting positional bigrams…")
    zone_counts = count_positional_bigrams(sents)
    for z in ZONES:
        print(f"  {z}: {sum(zone_counts[z].values()):,} bigrams  "
              f"({len(zone_counts[z]):,} unique)")

    print("Scoring…")
    df = score_bigrams(zone_counts)

    print_summary(df)

    out_csv = DATA / "positional_bigrams.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df):,} rows → {out_csv}")

    print("Building figure…")
    fig = build_figure(df)
    out_html = "positional_bigrams.html"
    offline.plot(fig, filename=out_html, auto_open=False)
    print(f"Saved → {out_html}")


if __name__ == "__main__":
    main()
