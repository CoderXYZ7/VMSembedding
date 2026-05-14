"""
Function-word identification scatter for the Voynich Manuscript.

Plots each word at (initial_fraction, context_entropy):
  - X axis: fraction of occurrences that are line-initial  (→ grammatical role?)
  - Y axis: Shannon entropy of context-word distribution   (→ semantic breadth)
  - Dot size: log(frequency)
  - Colour: primary manuscript section

Four interpretive quadrants:
  High init + High entropy  → probable function words / discourse markers
  High init + Low entropy   → formulaic openers (fixed phrases)
  Low init  + High entropy  → high-frequency content words
  Low init  + Low entropy   → specialised / section-specific terms

Usage:  python3 function_words.py [--min-freq N]   (default N=20)
Output: function_words.html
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


def load(min_freq: int) -> pd.DataFrame:
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    fam_path = DATA / "word_families.csv"
    if fam_path.exists():
        fam = pd.read_csv(fam_path).set_index("word")
        stats = stats.join(fam[["family_id", "family_core"]], how="left")
    else:
        stats["family_id"]   = -1
        stats["family_core"] = ""

    df = stats[stats["frequency"] >= min_freq].copy().reset_index()
    df["log_freq"] = np.log1p(df["frequency"])
    lmin, lmax = df["log_freq"].min(), df["log_freq"].max()
    df["dot_size"] = 5 + 20 * (df["log_freq"] - lmin) / (lmax - lmin + 1e-9)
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
            f"initial: {row.initial_fraction:.1%}<br>"
            f"entropy: {row.context_entropy:.2f}<br>"
            f"section: {row.primary_section}"
            + (f"<br>family: {row.family_core}"
               if hasattr(row, "family_core") and pd.notna(row.family_core) and row.family_core else "")
            for row in sub.itertuples()
        ]
        traces.append(go.Scatter(
            x=sub["initial_fraction"],
            y=sub["context_entropy"],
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

    # quadrant reference lines
    x_mid = df["initial_fraction"].median()
    y_mid = df["context_entropy"].median()

    fig = go.Figure(data=traces)
    fig.add_vline(x=x_mid, line_dash="dot", line_color="#bbb", line_width=1)
    fig.add_hline(y=y_mid, line_dash="dot", line_color="#bbb", line_width=1)

    # quadrant labels
    for (xa, ya, text) in [
        (0.02, df["context_entropy"].max() * 0.97,  "← content words (broad)"),
        (df["initial_fraction"].max() * 0.65, df["context_entropy"].max() * 0.97,
         "function words? →"),
        (0.02, df["context_entropy"].min() * 1.05,  "specialised terms"),
        (df["initial_fraction"].max() * 0.65, df["context_entropy"].min() * 1.05,
         "formulaic openers"),
    ]:
        fig.add_annotation(x=xa, y=ya, text=text, showarrow=False,
                           font=dict(size=10, color="#999"), xanchor="left")

    fig.update_layout(
        title="Voynich function-word scatter  "
              "(x = line-initial fraction, y = context entropy, size = log freq)",
        xaxis=dict(title="initial fraction (0 = never line-initial, 1 = always)",
                   range=[-0.01, df["initial_fraction"].max() + 0.05],
                   gridcolor="#f0f0f0"),
        yaxis=dict(title="context entropy (bits)",
                   gridcolor="#f0f0f0"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(title="Section", itemsizing="constant"),
        width=1100, height=780,
        margin=dict(l=60, r=20, t=80, b=60),
    )
    return fig


def main():
    min_freq = 20
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--min-freq" and i + 1 < len(args):
            min_freq = int(args[i + 1])

    print(f"Loading words (min_freq={min_freq})…")
    df = load(min_freq)
    print(f"  {len(df)} words")

    # identify candidates in each quadrant
    x_mid = df["initial_fraction"].median()
    y_mid = df["context_entropy"].median()

    fwords = df[(df["initial_fraction"] > x_mid) & (df["context_entropy"] > y_mid)]
    fwords = fwords.sort_values("initial_fraction", ascending=False)
    print(f"\nFunction-word candidates (high initial + high entropy):")
    for row in fwords.head(12).itertuples():
        print(f"  {row.word:<20} init={row.initial_fraction:.1%}  "
              f"entropy={row.context_entropy:.2f}  freq={int(row.frequency)}  "
              f"[{row.primary_section}]")

    fixed = df[(df["initial_fraction"] > x_mid) & (df["context_entropy"] <= y_mid)]
    fixed = fixed.sort_values("initial_fraction", ascending=False)
    print(f"\nFormulaic openers (high initial + low entropy):")
    for row in fixed.head(8).itertuples():
        print(f"  {row.word:<20} init={row.initial_fraction:.1%}  "
              f"entropy={row.context_entropy:.2f}  freq={int(row.frequency)}")

    print("\nBuilding figure…")
    fig = build_figure(df)

    out = "function_words.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
