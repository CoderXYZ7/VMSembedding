"""
Interactive 2D scatter of Voynich word embeddings (static HTML, no server).

Loads data/ files and opens a Plotly scatter in the default browser.
Four coloring modes:
  - By manuscript section
  - By word frequency (log scale)
  - By folio position (early → late)
  - By EVA prefix family (qo-, ch-, sh-, d-, o-, y-, s-, other)

Dot size scales with log(frequency). Top-60 most frequent words are labelled.
"""

import json
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline as offline
from pathlib import Path

DATA = Path("data")
LABEL_TOP_N = 60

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

# EVA prefix families — checked in order, first match wins
PREFIX_RULES = [
    ("qo-",    r"^qo",    "#e91e63"),
    ("ch-",    r"^ch",    "#3f51b5"),
    ("sh-",    r"^sh",    "#009688"),
    ("d-",     r"^d",     "#ff5722"),
    ("o-",     r"^o",     "#ffc107"),
    ("y-",     r"^y",     "#9c27b0"),
    ("s-",     r"^s[^h]", "#607d8b"),
    ("other",  r".",      "#bdbdbd"),
]

LANGUAGE_COLORS = {"A": "#1565c0", "B": "#b71c1c", "?": "#9e9e9e"}

POSITION_COLORS = {
    "initial": "#e65100",   # orange-red — line-start words
    "medial":  "#37474f",   # dark grey
    "final":   "#1b5e20",   # dark green — line-end words
}


def assign_prefix(word: str) -> tuple[str, str]:
    for label, pattern, color in PREFIX_RULES:
        if re.match(pattern, word):
            return label, color
    return "other", "#bdbdbd"


def load_data() -> pd.DataFrame:
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    coords = np.load(DATA / "embeddings_2d.npy")
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    df = pd.DataFrame({"word": words, "x": coords[:, 0], "y": coords[:, 1]})
    df = df.join(stats, on="word")
    df["log_freq"] = np.log1p(df["frequency"])
    df["primary_section"] = df["primary_section"].fillna("Unknown")
    df["primary_language"] = df["primary_language"].fillna("?")
    df["dominant_position"]  = df["dominant_position"].fillna("medial")  if "dominant_position"  in df.columns else "medial"
    df["initial_fraction"]   = df["initial_fraction"].fillna(0.0)        if "initial_fraction"   in df.columns else 0.0
    df["context_entropy"]    = df["context_entropy"].fillna(0.0)         if "context_entropy"    in df.columns else 0.0
    df["mean_folio_position"] = df["mean_folio_position"].fillna(0.5)
    df["rank"] = df["frequency"].rank(ascending=False)

    prefixes = df["word"].apply(assign_prefix)
    df["prefix_label"] = [p[0] for p in prefixes]
    df["prefix_color"] = [p[1] for p in prefixes]

    # dot size: 4–18 px scaled by log frequency
    log_min, log_max = df["log_freq"].min(), df["log_freq"].max()
    df["dot_size"] = 4 + 14 * (df["log_freq"] - log_min) / (log_max - log_min + 1e-9)
    return df


def make_hover(df: pd.DataFrame) -> list[str]:
    return [
        f"<b>{row.word}</b><br>"
        f"freq: {int(row.frequency)}<br>"
        f"section: {row.primary_section}<br>"
        f"sections seen: {row.sections_seen}<br>"
        f"folio pos: {row.mean_folio_position:.2f}<br>"
        f"prefix: {row.prefix_label}<br>"
        f"language: {row.primary_language}<br>"
        f"line pos: {row.dominant_position} ({row.initial_fraction:.0%} initial)<br>"
        f"context entropy: {row.context_entropy:.2f}"
        for row in df.itertuples()
    ]


def label_trace(df: pd.DataFrame) -> go.Scatter:
    top = df.nsmallest(LABEL_TOP_N, "rank")
    return go.Scatter(
        x=top["x"], y=top["y"],
        mode="text",
        text=top["word"],
        textfont=dict(size=9, color="rgba(40,40,40,0.65)"),
        textposition="top center",
        hoverinfo="skip",
        showlegend=False,
        name="_labels",
        visible=True,
    )


def section_traces(df: pd.DataFrame, hover: list[str]) -> list[go.Scatter]:
    traces = []
    for section, color in SECTION_COLORS.items():
        mask = df["primary_section"] == section
        if not mask.any():
            continue
        sub = df[mask]
        sub_hover = [h for h, m in zip(hover, mask) if m]
        traces.append(go.Scatter(
            x=sub["x"], y=sub["y"],
            mode="markers",
            name=section,
            marker=dict(color=color, size=sub["dot_size"], opacity=0.80, line=dict(width=0)),
            text=sub_hover,
            hovertemplate="%{text}<extra></extra>",
            visible=True,
        ))
    return traces


def freq_trace(df: pd.DataFrame, hover: list[str]) -> go.Scatter:
    return go.Scatter(
        x=df["x"], y=df["y"],
        mode="markers",
        name="_freq",
        marker=dict(
            color=df["log_freq"],
            colorscale="Viridis",
            size=df["dot_size"],
            opacity=0.80,
            line=dict(width=0),
            colorbar=dict(title="log(freq+1)", thickness=12),
            showscale=True,
        ),
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        visible=False,
    )


def position_trace(df: pd.DataFrame, hover: list[str]) -> go.Scatter:
    return go.Scatter(
        x=df["x"], y=df["y"],
        mode="markers",
        name="_position",
        marker=dict(
            color=df["mean_folio_position"],
            colorscale="RdYlGn_r",
            size=df["dot_size"],
            opacity=0.80,
            line=dict(width=0),
            colorbar=dict(title="folio pos", thickness=12),
            showscale=True,
        ),
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        visible=False,
    )


def prefix_traces(df: pd.DataFrame, hover: list[str]) -> list[go.Scatter]:
    traces = []
    for label, _, color in PREFIX_RULES:
        mask = df["prefix_label"] == label
        if not mask.any():
            continue
        sub = df[mask]
        sub_hover = [h for h, m in zip(hover, mask) if m]
        traces.append(go.Scatter(
            x=sub["x"], y=sub["y"],
            mode="markers",
            name=label,
            marker=dict(color=color, size=sub["dot_size"], opacity=0.80, line=dict(width=0)),
            text=sub_hover,
            hovertemplate="%{text}<extra></extra>",
            visible=False,
        ))
    return traces


def language_traces(df: pd.DataFrame, hover: list[str]) -> list[go.Scatter]:
    traces = []
    for lang, color in LANGUAGE_COLORS.items():
        mask = df["primary_language"] == lang
        if not mask.any():
            continue
        sub = df[mask]
        sub_hover = [h for h, m in zip(hover, mask) if m]
        label = {"A": "Language A (Herbal)", "B": "Language B (Stars/Balneo)", "?": "Unknown lang"}
        traces.append(go.Scatter(
            x=sub["x"], y=sub["y"],
            mode="markers",
            name=label.get(lang, lang),
            marker=dict(color=color, size=sub["dot_size"], opacity=0.80, line=dict(width=0)),
            text=sub_hover,
            hovertemplate="%{text}<extra></extra>",
            visible=False,
        ))
    return traces


def linepos_traces(df: pd.DataFrame, hover: list[str]) -> list[go.Scatter]:
    traces = []
    labels = {"initial": "Line-initial", "medial": "Line-medial", "final": "Line-final"}
    for pos, color in POSITION_COLORS.items():
        mask = df["dominant_position"] == pos
        if not mask.any():
            continue
        sub = df[mask]
        sub_hover = [h for h, m in zip(hover, mask) if m]
        traces.append(go.Scatter(
            x=sub["x"], y=sub["y"],
            mode="markers",
            name=labels[pos],
            marker=dict(color=color, size=sub["dot_size"], opacity=0.80, line=dict(width=0)),
            text=sub_hover,
            hovertemplate="%{text}<extra></extra>",
            visible=False,
        ))
    return traces


def entropy_trace(df: pd.DataFrame, hover: list[str]) -> go.Scatter:
    return go.Scatter(
        x=df["x"], y=df["y"],
        mode="markers",
        name="_entropy",
        marker=dict(
            color=df["context_entropy"],
            colorscale="Plasma",
            size=df["dot_size"],
            opacity=0.85,
            line=dict(width=0),
            colorbar=dict(title="context<br>entropy", thickness=12),
            showscale=True,
        ),
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        visible=False,
    )


def build_figure(df: pd.DataFrame) -> go.Figure:
    hover = make_hover(df)
    sec_trs  = section_traces(df, hover)
    freq_tr  = freq_trace(df, hover)
    pos_tr   = position_trace(df, hover)
    pre_trs  = prefix_traces(df, hover)
    lang_trs = language_traces(df, hover)
    lpos_trs = linepos_traces(df, hover)
    ent_tr   = entropy_trace(df, hover)
    lbl_tr   = label_trace(df)

    n_sec  = len(sec_trs)
    n_pre  = len(pre_trs)
    n_lang = len(lang_trs)
    n_lpos = len(lpos_trs)
    # trace order: sec... | freq | folio_pos | pre... | lang... | linepos... | entropy | labels
    all_traces = sec_trs + [freq_tr, pos_tr] + pre_trs + lang_trs + lpos_trs + [ent_tr, lbl_tr]
    lbl_idx = n_sec + 2 + n_pre + n_lang + n_lpos + 1

    def vis(mode: str) -> list[bool]:
        v = [False] * len(all_traces)
        if mode == "section":
            for i in range(n_sec): v[i] = True
        elif mode == "freq":
            v[n_sec] = True
        elif mode == "pos":
            v[n_sec + 1] = True
        elif mode == "prefix":
            for i in range(n_pre): v[n_sec + 2 + i] = True
        elif mode == "language":
            for i in range(n_lang): v[n_sec + 2 + n_pre + i] = True
        elif mode == "linepos":
            for i in range(n_lpos): v[n_sec + 2 + n_pre + n_lang + i] = True
        elif mode == "entropy":
            v[n_sec + 2 + n_pre + n_lang + n_lpos] = True
        v[lbl_idx] = True
        return v

    color_buttons = [
        dict(label="By section",   method="update",
             args=[{"visible": vis("section")},  {"showlegend": True}]),
        dict(label="By frequency", method="update",
             args=[{"visible": vis("freq")},     {"showlegend": False}]),
        dict(label="By folio pos", method="update",
             args=[{"visible": vis("pos")},      {"showlegend": False}]),
        dict(label="By prefix",    method="update",
             args=[{"visible": vis("prefix")},   {"showlegend": True}]),
        dict(label="By language",  method="update",
             args=[{"visible": vis("language")}, {"showlegend": True}]),
        dict(label="By line pos",  method="update",
             args=[{"visible": vis("linepos")},  {"showlegend": True}]),
        dict(label="By entropy",   method="update",
             args=[{"visible": vis("entropy")},  {"showlegend": False}]),
    ]

    label_buttons = [
        dict(label="Labels on",  method="restyle", args=[{"visible": True},  [lbl_idx]]),
        dict(label="Labels off", method="restyle", args=[{"visible": False}, [lbl_idx]]),
    ]

    fig = go.Figure(data=all_traces)
    fig.update_layout(
        title="Voynich Manuscript — word embedding space (word2vec · 64d → UMAP 2d)",
        updatemenus=[
            dict(type="dropdown", x=0.01, xanchor="left", y=1.14, yanchor="top",
                 buttons=color_buttons, showactive=True),
            dict(type="buttons",  x=0.44, xanchor="left", y=1.14, yanchor="top",
                 buttons=label_buttons, showactive=True),
        ],
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(title="", itemsizing="constant"),
        margin=dict(l=20, r=20, t=100, b=20),
        width=1200,
        height=820,
    )
    return fig


def main():
    print("Loading data…")
    df = load_data()
    print(f"  {len(df):,} words | dot size scaled by frequency | 7 coloring modes")

    print("Building figure…")
    fig = build_figure(df)

    out = "voynich_embeddings.html"
    offline.plot(fig, filename=out, auto_open=True)
    print(f"Visualization saved → {out}")


if __name__ == "__main__":
    main()
