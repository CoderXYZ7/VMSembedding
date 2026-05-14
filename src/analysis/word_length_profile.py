"""
Word-length profiling for the Voynich Manuscript.

Analyses how word length (in EVA characters) varies across:
  - Manuscript sections
  - Line position (initial / medial / final token)
  - Folio progression (rolling mean over folio windows)
  - Character-composition by length bucket

Usage:  python3 word_length_profile.py
Output: word_length_profile.html
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta  = pd.read_csv(DATA / "metadata.csv")
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    return sents, meta, stats


def token_records(sents: list, stats: pd.DataFrame) -> pd.DataFrame:
    """One row per token occurrence with length, position label, section."""
    sec_map = stats["primary_section"].to_dict()
    rows = []
    for sent in sents:
        n = len(sent)
        if n == 0:
            continue
        for i, w in enumerate(sent):
            if i == 0:
                pos = "initial"
            elif i == n - 1:
                pos = "final"
            else:
                pos = "medial"
            rows.append({
                "word":     w,
                "length":   len(w),
                "position": pos,
                "section":  sec_map.get(w, "Unknown"),
            })
    return pd.DataFrame(rows)


def folio_length_series(meta: pd.DataFrame) -> pd.DataFrame:
    """Mean word length per folio (folios sorted by their numeric index)."""
    meta = meta.copy()
    meta["word_length"] = meta["word"].str.len()
    folio_mean = (
        meta.groupby("folio")["word_length"]
        .mean()
        .reset_index()
        .rename(columns={"word_length": "mean_length"})
    )
    # sort folios by natural order
    def folio_sort_key(f):
        import re
        m = re.match(r"f(\d+)", str(f))
        return int(m.group(1)) if m else 9999
    folio_mean["sort_key"] = folio_mean["folio"].apply(folio_sort_key)
    folio_mean = folio_mean.sort_values("sort_key").reset_index(drop=True)
    folio_mean["rolling"] = folio_mean["mean_length"].rolling(5, center=True, min_periods=1).mean()
    return folio_mean


def char_composition(df: pd.DataFrame) -> pd.DataFrame:
    """Mean character-type fractions by word-length bucket."""
    vowels   = set("aeiou")
    semivowels = set("yh")
    rows = []
    for length_bucket in range(2, 13):
        sub = df[df["length"] == length_bucket]["word"]
        if len(sub) < 10:
            continue
        all_chars = "".join(sub)
        n = len(all_chars)
        if n == 0:
            continue
        rows.append({
            "length":    length_bucket,
            "n_words":   len(sub),
            "vowel_frac":     sum(c in vowels    for c in all_chars) / n,
            "semivowel_frac": sum(c in semivowels for c in all_chars) / n,
            "consonant_frac": sum(c not in vowels | semivowels for c in all_chars) / n,
        })
    return pd.DataFrame(rows)


def build_figure(df: pd.DataFrame, folio_df: pd.DataFrame,
                 comp_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Word length by section (box)",
            "Word length by line position",
            "Mean word length across folios (rolling-5 window)",
            "Character composition by word length",
        ],
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    # ── section box ───────────────────────────────────────────────────────────
    for sec, color in SECTION_COLORS.items():
        sub = df[df["section"] == sec]["length"]
        if sub.empty:
            continue
        fig.add_trace(go.Box(
            y=sub, name=sec, marker_color=color, boxmean=True,
            hovertemplate=f"{sec}<br>length=%{{y}}<extra></extra>",
        ), row=1, col=1)

    # ── position violin ───────────────────────────────────────────────────────
    pos_colors = {"initial": "#e65100", "medial": "#37474f", "final": "#1b5e20"}
    for pos, color in pos_colors.items():
        sub = df[df["position"] == pos]["length"]
        fig.add_trace(go.Violin(
            y=sub, name=pos, fillcolor=color,
            line_color=color, opacity=0.7, box_visible=True, meanline_visible=True,
            hovertemplate=f"{pos}<br>length=%{{y}}<extra></extra>",
        ), row=1, col=2)

    # ── folio time series ─────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=folio_df.index, y=folio_df["mean_length"],
        mode="markers", name="per-folio mean",
        marker=dict(color="#bdbdbd", size=4),
        hovertemplate="folio=%{customdata}<br>mean_len=%{y:.2f}<extra></extra>",
        customdata=folio_df["folio"],
        showlegend=True,
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=folio_df.index, y=folio_df["rolling"],
        mode="lines", name="rolling mean (5)",
        line=dict(color="#1565c0", width=2),
        hoverinfo="skip", showlegend=True,
    ), row=2, col=1)

    # ── stacked bar: char composition ─────────────────────────────────────────
    for col_name, color, label in [
        ("vowel_frac",     "#43a047", "vowels (a e i o u)"),
        ("semivowel_frac", "#fb8c00", "semi-vowels (y h)"),
        ("consonant_frac", "#1e88e5", "consonants"),
    ]:
        fig.add_trace(go.Bar(
            x=comp_df["length"],
            y=comp_df[col_name],
            name=label,
            marker_color=color,
            hovertemplate=f"{label}<br>length=%{{x}}<br>frac=%{{y:.2f}}<extra></extra>",
        ), row=2, col=2)

    fig.update_layout(
        barmode="stack",
        title="Voynich Manuscript — Word Length Profiling",
        width=1200, height=900,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=40, t=100, b=60),
        showlegend=True,
    )
    fig.update_yaxes(title_text="length (chars)", row=1, col=1)
    fig.update_yaxes(title_text="length (chars)", row=1, col=2)
    fig.update_xaxes(title_text="folio index", row=2, col=1)
    fig.update_yaxes(title_text="mean length", row=2, col=1)
    fig.update_xaxes(title_text="word length (chars)", row=2, col=2)
    fig.update_yaxes(title_text="character fraction", row=2, col=2)
    return fig


def print_summary(df: pd.DataFrame, folio_df: pd.DataFrame):
    print(f"\nWord length summary ({len(df):,} token occurrences)")
    print(f"  Overall: mean={df['length'].mean():.2f}  "
          f"median={df['length'].median():.0f}  "
          f"mode={df['length'].mode().iloc[0]}")

    print("\n  By section (mean):")
    for sec, grp in df.groupby("section"):
        print(f"    {sec:<18}  mean={grp['length'].mean():.2f}  "
              f"n={len(grp):,}")

    print("\n  By line position (mean):")
    for pos, grp in df.groupby("position"):
        print(f"    {pos:<10}  mean={grp['length'].mean():.2f}  "
              f"n={len(grp):,}")

    first_folio  = folio_df.iloc[0]
    last_folio   = folio_df.iloc[-1]
    print(f"\n  Folio trend: "
          f"first-folio mean={first_folio['mean_length']:.2f}  "
          f"last-folio mean={last_folio['mean_length']:.2f}  "
          f"(Δ={last_folio['mean_length']-first_folio['mean_length']:+.2f})")


def main():
    print("Loading data…")
    sents, meta, stats = load()

    df = token_records(sents, stats)
    folio_df = folio_length_series(meta)
    comp_df  = char_composition(df)

    print_summary(df, folio_df)

    print("Building figure…")
    fig = build_figure(df, folio_df, comp_df)
    out = "word_length_profile.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
