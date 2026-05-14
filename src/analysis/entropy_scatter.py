"""
Directional entropy asymmetry scatter for Voynich words.

Plots each word at (prev_entropy, next_entropy):
  - X axis: entropy of the preceding-word distribution  (what comes before?)
  - Y axis: entropy of the following-word distribution  (what comes after?)
  - Diagonal = symmetric words (neither position is more constrained)
  - Above diagonal (next > prev): diverse successors, constrained predecessors
      → "suffix-frame" words — specific things precede them
  - Below diagonal (prev > next): diverse predecessors, constrained successors
      → "prefix-frame" words — specific things follow them

Dot size: log(frequency).  Colour: primary section.
Dashed diagonal reference line added for orientation.

Usage:  python3 entropy_scatter.py [--min-freq N]   (default N=20)
Output: entropy_scatter.html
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
    "Balneological": "#9c27b0",
    "Zodiac":        "#ff9800",
    "Cosmological":  "#f44336",
    "Stars":         "#00bcd4",
    "Text-only":     "#795548",
    "Unknown":       "#9e9e9e",
}

QUADRANT_LABELS = [
    # (x_frac, y_frac, text, xanchor)
    (0.03,  0.97, "← diverse after<br>constrained before<br>(suffix-frame)", "left"),
    (0.97,  0.03, "constrained after<br>diverse before →<br>(prefix-frame)",  "right"),
    (0.03,  0.03, "both constrained<br>(fixed phrase)",                        "left"),
    (0.97,  0.97, "both diverse<br>(free context)",                            "right"),
]


def load(min_freq: int) -> pd.DataFrame:
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    df = stats[stats["frequency"] >= min_freq].copy().reset_index()
    df["log_freq"] = np.log1p(df["frequency"])
    lmin, lmax = df["log_freq"].min(), df["log_freq"].max()
    df["dot_size"] = 5 + 20 * (df["log_freq"] - lmin) / (lmax - lmin + 1e-9)
    df["asymmetry"] = df["next_entropy"] - df["prev_entropy"]
    df["primary_section"] = df["primary_section"].fillna("Unknown")
    return df


def build_figure(df: pd.DataFrame) -> go.Figure:
    traces = []
    for sec, color in SECTION_COLORS.items():
        sub = df[df["primary_section"] == sec]
        if sub.empty:
            continue
        hover = [
            f"<b>{row.word}</b><br>"
            f"freq: {int(row.frequency)}<br>"
            f"prev entropy: {row.prev_entropy:.2f} bits<br>"
            f"next entropy: {row.next_entropy:.2f} bits<br>"
            f"asymmetry: {row.asymmetry:+.2f}<br>"
            f"initial: {row.initial_fraction:.1%}<br>"
            f"section: {row.primary_section}"
            for row in sub.itertuples()
        ]
        traces.append(go.Scatter(
            x=sub["prev_entropy"],
            y=sub["next_entropy"],
            mode="markers+text",
            name=sec,
            marker=dict(color=color, size=sub["dot_size"],
                        opacity=0.80, line=dict(width=0.5, color="white")),
            text=sub["word"],
            textfont=dict(size=8, color="rgba(30,30,30,0.55)"),
            textposition="top center",
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
        ))

    xmin = df["prev_entropy"].min() * 0.97
    xmax = df["prev_entropy"].max() * 1.02
    ymin = df["next_entropy"].min() * 0.97
    ymax = df["next_entropy"].max() * 1.02
    diag = [min(xmin, ymin), max(xmax, ymax)]

    fig = go.Figure(data=traces)

    # diagonal reference
    fig.add_trace(go.Scatter(
        x=diag, y=diag,
        mode="lines",
        line=dict(dash="dot", color="#ccc", width=1),
        hoverinfo="skip", showlegend=False, name="_diag",
    ))

    # quadrant labels
    for xf, yf, text, xa in QUADRANT_LABELS:
        fig.add_annotation(
            x=xmin + xf * (xmax - xmin),
            y=ymin + yf * (ymax - ymin),
            text=text, showarrow=False,
            font=dict(size=9, color="#aaa"),
            xanchor=xa, yanchor="middle", align=xa,
        )

    fig.update_layout(
        title="Voynich directional entropy scatter — "
              "prev_entropy (x) vs next_entropy (y)  "
              "· words above diagonal have more diverse successors",
        xaxis=dict(title="prev-word entropy (bits) — diversity of what precedes",
                   gridcolor="#f0f0f0"),
        yaxis=dict(title="next-word entropy (bits) — diversity of what follows",
                   gridcolor="#f0f0f0"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(title="Section", itemsizing="constant"),
        width=1050, height=780,
        margin=dict(l=70, r=20, t=80, b=70),
    )
    return fig


def main():
    min_freq = 20
    for i, a in enumerate(sys.argv[1:]):
        if a == "--min-freq" and i + 2 <= len(sys.argv) - 1:
            min_freq = int(sys.argv[i + 2])

    print(f"Loading words (min_freq={min_freq})…")
    df = load(min_freq)
    print(f"  {len(df)} words")

    # top asymmetric words
    above = df[df["asymmetry"] > 0].nlargest(10, "asymmetry")
    below = df[df["asymmetry"] < 0].nsmallest(10, "asymmetry")

    print("\nSuffix-frame words (next > prev — constrained predecessors):")
    for row in above.itertuples():
        print(f"  {row.word:<18} next={row.next_entropy:.2f}  "
              f"prev={row.prev_entropy:.2f}  Δ={row.asymmetry:+.2f}  "
              f"freq={int(row.frequency)}")

    print("\nPrefix-frame words (prev > next — constrained successors):")
    for row in below.itertuples():
        print(f"  {row.word:<18} next={row.next_entropy:.2f}  "
              f"prev={row.prev_entropy:.2f}  Δ={row.asymmetry:+.2f}  "
              f"freq={int(row.frequency)}")

    print("\nBuilding figure…")
    fig = build_figure(df)
    out = "entropy_scatter.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
