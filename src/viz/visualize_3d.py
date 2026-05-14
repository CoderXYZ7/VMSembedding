"""
Interactive 3D word-embedding scatter for Voynich words.

Uses UMAP 3D coordinates (data/embeddings_3d.npy).
If the file is missing, runs UMAP 3D reduction first.

Coloring modes (radio buttons):
  section · frequency · prefix · language · HMM state

Usage:  python3 visualize_3d.py
Output: voynich_3d.html
"""

import json
import re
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

HMM_PALETTE = [
    "#e53935", "#8e24aa", "#1e88e5", "#00897b",
    "#fb8c00", "#6d4c41", "#26c6da", "#43a047",
]

PREFIX_RULES = [
    ("qo-", r"^qo",    "#e91e63"),
    ("ch-", r"^ch",    "#3f51b5"),
    ("sh-", r"^sh",    "#009688"),
    ("d-",  r"^d",     "#ff5722"),
    ("o-",  r"^o[^q]", "#ffc107"),
    ("y-",  r"^y",     "#9c27b0"),
    ("s-",  r"^s[^h]", "#607d8b"),
    ("other", r".",    "#bdbdbd"),
]

LABEL_TOP_N = 80


def assign_prefix(word: str) -> tuple[str, str]:
    for label, pattern, color in PREFIX_RULES:
        if re.match(pattern, word):
            return label, color
    return "other", "#bdbdbd"


def ensure_3d_coords():
    path = DATA / "embeddings_3d.npy"
    if not path.exists():
        print("3D coordinates not found — computing UMAP 3D…")
        import umap as umap_lib
        emb = np.load(DATA / "embeddings.npy").astype(np.float32)
        coords = umap_lib.UMAP(
            n_components=3, n_neighbors=15, min_dist=0.1, random_state=42
        ).fit_transform(emb).astype(np.float32)
        np.save(path, coords)
        print(f"  Saved {path}")
    return np.load(path)


def load_data():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    coords = ensure_3d_coords()

    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    hmm_path = DATA / "hmm_states.csv"
    hmm_map: dict = {}
    if hmm_path.exists():
        hmm_df = pd.read_csv(hmm_path)
        # best state per word = highest emit_prob
        best = (hmm_df.sort_values("emit_prob", ascending=False)
                .drop_duplicates("word")
                .set_index("word")["hmm_state"])
        hmm_map = best.to_dict()

    df = pd.DataFrame({"word": words,
                        "x": coords[:, 0],
                        "y": coords[:, 1],
                        "z": coords[:, 2]})
    df = df.join(stats, on="word")
    df["primary_section"] = df["primary_section"].fillna("Unknown")
    df["primary_language"] = df["primary_language"].fillna("?")
    df["log_freq"] = np.log1p(df["frequency"])
    lmin, lmax = df["log_freq"].min(), df["log_freq"].max()
    df["dot_size"] = 3 + 8 * (df["log_freq"] - lmin) / (lmax - lmin + 1e-9)
    df["rank"] = df["frequency"].rank(ascending=False)
    df["hmm_state"] = df["word"].map(hmm_map).fillna(-1).astype(int)

    pfx = df["word"].apply(assign_prefix)
    df["prefix_label"] = [p[0] for p in pfx]
    df["prefix_color"] = [p[1] for p in pfx]

    return df, words


def hover_text(df: pd.DataFrame) -> list[str]:
    return [
        f"<b>{row.word}</b><br>"
        f"freq: {int(row.frequency)}<br>"
        f"section: {row.primary_section}<br>"
        f"hmm_state: {row.hmm_state if row.hmm_state >= 0 else '?'}"
        for row in df.itertuples()
    ]


def build_section_traces(df: pd.DataFrame, hover: list[str]) -> list:
    traces = []
    for sec, color in SECTION_COLORS.items():
        mask = df["primary_section"] == sec
        if not mask.any():
            continue
        sub = df[mask]
        sub_hover = [hover[i] for i in sub.index]
        traces.append(go.Scatter3d(
            x=sub["x"], y=sub["y"], z=sub["z"],
            mode="markers",
            name=sec,
            marker=dict(color=color, size=sub["dot_size"], opacity=0.75,
                        line=dict(width=0)),
            text=sub_hover,
            hovertemplate="%{text}<extra></extra>",
        ))
    return traces


def build_freq_traces(df: pd.DataFrame, hover: list[str]) -> list:
    return [go.Scatter3d(
        x=df["x"], y=df["y"], z=df["z"],
        mode="markers", name="frequency",
        marker=dict(color=df["log_freq"], colorscale="Viridis",
                    size=df["dot_size"], opacity=0.75,
                    colorbar=dict(title="log(freq)", thickness=12),
                    showscale=True, line=dict(width=0)),
        text=hover, hovertemplate="%{text}<extra></extra>",
    )]


def build_prefix_traces(df: pd.DataFrame, hover: list[str]) -> list:
    traces = []
    for label, _, color in PREFIX_RULES:
        mask = df["prefix_label"] == label
        if not mask.any():
            continue
        sub = df[mask]
        sub_hover = [hover[i] for i in sub.index]
        traces.append(go.Scatter3d(
            x=sub["x"], y=sub["y"], z=sub["z"],
            mode="markers", name=label,
            marker=dict(color=color, size=sub["dot_size"], opacity=0.75,
                        line=dict(width=0)),
            text=sub_hover, hovertemplate="%{text}<extra></extra>",
        ))
    return traces


def build_hmm_traces(df: pd.DataFrame, hover: list[str]) -> list:
    traces = []
    for s in sorted(df["hmm_state"].unique()):
        mask = df["hmm_state"] == s
        sub  = df[mask]
        sub_hover = [hover[i] for i in sub.index]
        color = HMM_PALETTE[s % len(HMM_PALETTE)] if s >= 0 else "#bdbdbd"
        label = f"State {s}" if s >= 0 else "unassigned"
        traces.append(go.Scatter3d(
            x=sub["x"], y=sub["y"], z=sub["z"],
            mode="markers", name=label,
            marker=dict(color=color, size=sub["dot_size"], opacity=0.75,
                        line=dict(width=0)),
            text=sub_hover, hovertemplate="%{text}<extra></extra>",
        ))
    return traces


def label_trace(df: pd.DataFrame) -> go.Scatter3d:
    top = df.nsmallest(LABEL_TOP_N, "rank")
    return go.Scatter3d(
        x=top["x"], y=top["y"], z=top["z"],
        mode="text",
        text=top["word"],
        textfont=dict(size=8, color="rgba(30,30,30,0.55)"),
        hoverinfo="skip", showlegend=False, name="_labels",
    )


def build_buttons(df: pd.DataFrame, hover: list[str]) -> list:
    modes = {
        "Section":    build_section_traces(df, hover),
        "Frequency":  build_freq_traces(df, hover),
        "EVA Prefix": build_prefix_traces(df, hover),
        "HMM State":  build_hmm_traces(df, hover),
    }
    lbl = label_trace(df)
    # collect all traces in a flat list
    all_traces = []
    vis_map = {}
    for mode_name, traces in modes.items():
        start = len(all_traces)
        all_traces.extend(traces)
        vis_map[mode_name] = (start, len(all_traces))
    all_traces.append(lbl)
    label_idx = len(all_traces) - 1

    buttons = []
    for mode_name in modes:
        s, e = vis_map[mode_name]
        visibility = [i >= s and i < e or i == label_idx
                      for i in range(len(all_traces))]
        buttons.append(dict(
            label=mode_name,
            method="update",
            args=[{"visible": visibility}],
        ))
    return buttons, all_traces


def main():
    print("Loading data…")
    df, words = load_data()
    print(f"  {len(df):,} words, 3D UMAP shape {df[['x','y','z']].values.shape}")

    hover = hover_text(df)
    buttons, all_traces = build_buttons(df, hover)

    # show only section traces by default
    default_vis = [t.name not in ("_labels",) and
                   (isinstance(t, go.Scatter3d) and t.name in SECTION_COLORS or
                    t.name == "_labels")
                   for t in all_traces]
    # simpler: show first group + labels
    n_sec = sum(1 for _, c in SECTION_COLORS.items()
                if (df["primary_section"] == _).any())
    default_vis = ([True] * n_sec +
                   [False] * (len(all_traces) - n_sec - 1) +
                   [True])

    for i, t in enumerate(all_traces):
        t.visible = default_vis[i]

    fig = go.Figure(data=all_traces)
    fig.update_layout(
        title="Voynich Manuscript — 3D Word Embedding (UMAP 3D)",
        scene=dict(
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False,
                       title=""),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False,
                       title=""),
            zaxis=dict(showticklabels=False, showgrid=False, zeroline=False,
                       title=""),
            bgcolor="white",
        ),
        paper_bgcolor="white",
        width=1200, height=900,
        margin=dict(l=0, r=0, t=60, b=0),
        legend=dict(itemsizing="constant"),
        updatemenus=[dict(
            buttons=buttons,
            direction="right",
            x=0.0, xanchor="left",
            y=1.08, yanchor="top",
            type="buttons",
            showactive=True,
            bgcolor="#f5f5f5",
            bordercolor="#ccc",
        )],
    )

    out = "voynich_3d.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
