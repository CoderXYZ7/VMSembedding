"""
Line-level structure analysis for the Voynich Manuscript.

Studies:
  - First-word and last-word distributions per line
  - Line-length distribution (tokens per line)
  - Line-template fingerprints: word-family tags (FT clusters) form a
    "shape" string; find the most common shape patterns
  - Section-level differences in line structure

Usage:  python3 line_structure.py
Output: line_structure.html,  data/line_stats.csv
"""

import json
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
    meta = pd.read_csv(DATA / "metadata.csv")
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    fam_path = DATA / "word_families.csv"
    fam_df = pd.read_csv(fam_path) if fam_path.exists() else None
    return sents, meta, stats, fam_df


def line_records(sents: list, stats: pd.DataFrame, fam_df) -> pd.DataFrame:
    """One row per line: first_word, last_word, length, section, folio."""
    # map word → section and family_core
    sec_map = stats["primary_section"].to_dict()
    fam_map: dict = {}
    if fam_df is not None:
        fam_map = fam_df.set_index("word")["family_core"].to_dict()

    rows = []
    for sent in sents:
        if not sent:
            continue
        # folio comes from metadata keyed by first word occurrence
        # we'll use primary section of the first word as proxy
        fw = sent[0]
        lw = sent[-1]
        section = sec_map.get(fw, "Unknown")
        family_seq = [fam_map.get(w, w[:3]) for w in sent]
        family_seq = [t if isinstance(t, str) else w[:3] for t, w in zip(family_seq, sent)]
        template = " ".join(t[:4] for t in family_seq)
        rows.append({
            "first_word":  fw,
            "last_word":   lw,
            "length":      len(sent),
            "section":     section,
            "template":    template,
            "words":       " ".join(sent),
        })
    return pd.DataFrame(rows)


def build_figure(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Top 30 first-words per line",
            "Top 30 last-words per line",
            "Line-length distribution (tokens)",
            "Section line-length comparison",
        ],
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    # ── first words ───────────────────────────────────────────────────────────
    fw_cnt = df["first_word"].value_counts().head(30)
    fig.add_trace(go.Bar(
        x=fw_cnt.index.tolist(),
        y=fw_cnt.values.tolist(),
        marker_color="#4caf50",
        hovertemplate="%{x}: %{y:,}<extra></extra>",
        showlegend=False,
    ), row=1, col=1)

    # ── last words ────────────────────────────────────────────────────────────
    lw_cnt = df["last_word"].value_counts().head(30)
    fig.add_trace(go.Bar(
        x=lw_cnt.index.tolist(),
        y=lw_cnt.values.tolist(),
        marker_color="#9c27b0",
        hovertemplate="%{x}: %{y:,}<extra></extra>",
        showlegend=False,
    ), row=1, col=2)

    # ── length histogram ──────────────────────────────────────────────────────
    fig.add_trace(go.Histogram(
        x=df["length"],
        nbinsx=20,
        marker_color="#1565c0",
        opacity=0.8,
        hovertemplate="length=%{x}<br>lines=%{y}<extra></extra>",
        showlegend=False,
    ), row=2, col=1)

    # ── section box ───────────────────────────────────────────────────────────
    for sec, color in SECTION_COLORS.items():
        sub = df[df["section"] == sec]
        if sub.empty:
            continue
        fig.add_trace(go.Box(
            y=sub["length"],
            name=sec,
            marker_color=color,
            boxmean=True,
            hovertemplate=f"{sec}<br>length=%{{y}}<extra></extra>",
        ), row=2, col=2)

    fig.update_layout(
        title="Voynich Manuscript — Line Structure Analysis",
        width=1200, height=900,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=40, t=100, b=60),
        showlegend=True,
    )
    fig.update_xaxes(tickfont=dict(size=8), row=1, col=1, tickangle=45)
    fig.update_xaxes(tickfont=dict(size=8), row=1, col=2, tickangle=45)
    return fig


def print_summary(df: pd.DataFrame):
    print(f"\nLine-structure summary ({len(df):,} lines)")

    print(f"\n  Length: mean={df['length'].mean():.2f}  "
          f"median={df['length'].median():.0f}  "
          f"max={df['length'].max()}")

    print("\n  Top 20 first-words:")
    for w, c in df["first_word"].value_counts().head(20).items():
        pct = c / len(df)
        print(f"    {w:<18} {c:4d}  ({pct:.1%})")

    print("\n  Top 20 last-words:")
    for w, c in df["last_word"].value_counts().head(20).items():
        pct = c / len(df)
        print(f"    {w:<18} {c:4d}  ({pct:.1%})")

    print("\n  Section line-length (mean):")
    for sec, grp in df.groupby("section"):
        print(f"    {sec:<18} n={len(grp):4d}  mean_len={grp['length'].mean():.2f}")

    print("\n  Top 15 line templates (word-family sequence):")
    for tmpl, cnt in df["template"].value_counts().head(15).items():
        print(f"    [{cnt:3d}×]  {tmpl}")

    # first-word / last-word overlap
    fw_set = set(df["first_word"].value_counts().head(30).index)
    lw_set = set(df["last_word"].value_counts().head(30).index)
    both = fw_set & lw_set
    print(f"\n  Words in both top-30 first AND last: {', '.join(sorted(both))}")


def main():
    print("Loading data…")
    sents, _, stats, fam_df = load()
    print(f"  {len(sents):,} lines")

    df = line_records(sents, stats, fam_df)

    print_summary(df)

    df.to_csv(DATA / "line_stats.csv", index=False)
    print(f"\nSaved data/line_stats.csv")

    print("Building figure…")
    fig = build_figure(df)
    out = "line_structure.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
