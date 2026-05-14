"""
Folio-level embedding visualization.

Mean-pools word vectors per folio to produce one embedding per folio page,
then projects to 2D with UMAP and renders an interactive Plotly scatter.

Each folio point reveals: do manuscript sections cluster together?
Does the embedding space reflect the manuscript's physical/thematic structure?

Inputs:  data/embeddings.npy, data/vocab.json, data/metadata.csv, data/word_stats.csv
Outputs: folio_embeddings.html
"""

import json
import numpy as np
import pandas as pd
import umap
import plotly.graph_objects as go
import plotly.offline as offline
from pathlib import Path
from collections import Counter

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


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    embeddings = np.load(DATA / "embeddings.npy").astype(np.float32)
    word_to_vec = {w: embeddings[i] for i, w in enumerate(words)}

    meta  = pd.read_csv(DATA / "metadata.csv")
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    return word_to_vec, meta, stats


def build_folio_vectors(word_to_vec: dict, meta: pd.DataFrame) -> pd.DataFrame:
    dim = next(iter(word_to_vec.values())).shape[0]
    rows = []
    for folio, group in meta.groupby("folio"):
        vecs = [word_to_vec[w] for w in group["word"] if w in word_to_vec]
        if not vecs:
            continue
        mean_vec = np.mean(vecs, axis=0)

        sections = Counter(group["section"])
        primary_section = sections.most_common(1)[0][0]
        quire = group["quire"].iloc[0]
        language = Counter(group["language"]).most_common(1)[0][0]
        folio_idx = group["folio_idx"].iloc[0]
        n_tokens = len(group)
        n_unique = group["word"].nunique()

        rows.append({
            "folio":           folio,
            "primary_section": primary_section,
            "quire":           quire,
            "language":        language,
            "folio_idx":       folio_idx,
            "n_tokens":        n_tokens,
            "n_unique":        n_unique,
            "vec":             mean_vec,
        })

    df_meta = pd.DataFrame([{k: v for k, v in r.items() if k != "vec"} for r in rows])
    vecs = np.stack([r["vec"] for r in rows]).astype(np.float32)
    return df_meta, vecs


def reduce_2d(vecs: np.ndarray, n_neighbors: int = 10) -> np.ndarray:
    reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors,
                        min_dist=0.15, random_state=42)
    return reducer.fit_transform(vecs).astype(np.float32)


def build_figure(df: pd.DataFrame, coords: np.ndarray) -> go.Figure:
    df = df.copy()
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    # dot size: scale with n_tokens
    log_tok = np.log1p(df["n_tokens"])
    df["dot_size"] = 8 + 14 * (log_tok - log_tok.min()) / (log_tok.max() - log_tok.min() + 1e-9)

    hover = [
        f"<b>{row.folio}</b><br>"
        f"section: {row.primary_section}<br>"
        f"quire: {row.quire} · language: {row.language}<br>"
        f"tokens: {row.n_tokens} · unique: {row.n_unique}<br>"
        f"folio idx: {row.folio_idx:.0f}"
        for row in df.itertuples()
    ]

    # ── coloring by section ──
    sec_traces = []
    for section, color in SECTION_COLORS.items():
        mask = df["primary_section"] == section
        if not mask.any():
            continue
        sub = df[mask]
        sec_traces.append(go.Scatter(
            x=sub["x"], y=sub["y"],
            mode="markers+text",
            name=section,
            text=sub["folio"],
            textposition="top center",
            textfont=dict(size=8, color="rgba(40,40,40,0.7)"),
            marker=dict(color=color, size=sub["dot_size"], opacity=0.85,
                        line=dict(width=1, color="white")),
            hovertemplate=[hover[i] + "<extra></extra>" for i in sub.index],
            visible=True,
        ))

    # ── coloring by quire ──
    quires = sorted(df["quire"].unique())
    quire_colors = [f"hsl({int(360 * i / len(quires))},65%,50%)" for i in range(len(quires))]
    quire_traces = []
    for quire, color in zip(quires, quire_colors):
        mask = df["quire"] == quire
        sub = df[mask]
        quire_traces.append(go.Scatter(
            x=sub["x"], y=sub["y"],
            mode="markers+text",
            name=f"Quire {quire}",
            text=sub["folio"],
            textposition="top center",
            textfont=dict(size=8, color="rgba(40,40,40,0.7)"),
            marker=dict(color=color, size=sub["dot_size"], opacity=0.85,
                        line=dict(width=1, color="white")),
            hovertemplate=[hover[i] + "<extra></extra>" for i in sub.index],
            visible=False,
        ))

    # ── coloring by folio position (manuscript order) ──
    pos_trace = go.Scatter(
        x=df["x"], y=df["y"],
        mode="markers+text",
        name="folio order",
        text=df["folio"],
        textposition="top center",
        textfont=dict(size=8, color="rgba(40,40,40,0.7)"),
        marker=dict(
            color=df["folio_idx"],
            colorscale="Viridis",
            size=df["dot_size"],
            opacity=0.85,
            line=dict(width=1, color="white"),
            colorbar=dict(title="folio idx", thickness=12),
            showscale=True,
        ),
        hovertemplate=[h + "<extra></extra>" for h in hover],
        visible=False,
    )

    n_sec   = len(sec_traces)
    n_quire = len(quire_traces)
    all_traces = sec_traces + quire_traces + [pos_trace]

    def vis(mode: str) -> list[bool]:
        v = [False] * len(all_traces)
        if mode == "section":
            for i in range(n_sec): v[i] = True
        elif mode == "quire":
            for i in range(n_quire): v[n_sec + i] = True
        elif mode == "order":
            v[n_sec + n_quire] = True
        return v

    buttons = [
        dict(label="By section",      method="update",
             args=[{"visible": vis("section")}, {"showlegend": True}]),
        dict(label="By quire",        method="update",
             args=[{"visible": vis("quire")},   {"showlegend": True}]),
        dict(label="By folio order",  method="update",
             args=[{"visible": vis("order")},   {"showlegend": False}]),
    ]

    fig = go.Figure(data=all_traces)
    fig.update_layout(
        title="Voynich Manuscript — folio-level embedding space (mean-pooled word2vec → UMAP 2d)",
        updatemenus=[dict(
            type="dropdown", x=0.01, xanchor="left", y=1.12, yanchor="top",
            buttons=buttons, showactive=True,
        )],
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(itemsizing="constant"),
        margin=dict(l=20, r=20, t=80, b=20),
        width=1100, height=800,
    )
    return fig


def main():
    print("Loading word vectors and metadata…")
    word_to_vec, meta, stats = load()
    print(f"  {len(word_to_vec):,} word vectors")

    print("Building folio-level mean vectors…")
    df_meta, vecs = build_folio_vectors(word_to_vec, meta)
    print(f"  {len(df_meta):,} folios")

    print("Running UMAP on folio vectors…")
    coords = reduce_2d(vecs, n_neighbors=min(10, len(df_meta) - 1))
    np.save(DATA / "folio_embeddings_2d.npy", coords)

    print("Building figure…")
    fig = build_figure(df_meta, coords)

    out = "folio_embeddings.html"
    offline.plot(fig, filename=out, auto_open=True)
    print(f"Visualization saved → {out}")

    # quick summary
    print("\nSection distribution across folios:")
    print(df_meta["primary_section"].value_counts().to_string())


if __name__ == "__main__":
    main()
