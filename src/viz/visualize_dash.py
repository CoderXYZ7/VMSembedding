"""
Interactive Dash visualizer for Voynich word embeddings.

Run:  python3 visualize_dash.py
Then open http://127.0.0.1:8050 in your browser.

Features:
  - Scatter coloured by section / frequency / folio position / EVA prefix / language A·B
  - Dot size scales with log(frequency)
  - Click any word → nearest-neighbour panel (cosine similarity)
  - Search box → highlights the matching word and its neighbours
  - Vector analogy: "word1 - word2 + word3 = ?" in the sidebar
  - Top-60 word labels toggle
"""

import json
import re
import numpy as np
import pandas as pd
from pathlib import Path

import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go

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

LANGUAGE_COLORS = {
    "A": ("#1565c0", "Language A  (mainly Herbal)"),
    "B": ("#b71c1c", "Language B  (Stars / Balneo)"),
    "?": ("#9e9e9e", "Unknown lang"),
}

PREFIX_RULES = [
    ("qo-", r"^qo",    "#e91e63"),
    ("ch-", r"^ch",    "#3f51b5"),
    ("sh-", r"^sh",    "#009688"),
    ("d-",  r"^d",     "#ff5722"),
    ("o-",  r"^o",     "#ffc107"),
    ("y-",  r"^y",     "#9c27b0"),
    ("s-",  r"^s[^h]", "#607d8b"),
    ("other", r".",    "#bdbdbd"),
]

POSITION_COLORS = {
    "initial": ("#e65100", "Line-initial"),
    "medial":  ("#37474f", "Line-medial"),
    "final":   ("#1b5e20", "Line-final"),
}

LABEL_TOP_N = 60
N_NEIGHBORS = 12


# ── data loading ─────────────────────────────────────────────────────────────

def assign_prefix(word: str) -> tuple[str, str]:
    for label, pattern, color in PREFIX_RULES:
        if re.match(pattern, word):
            return label, color
    return "other", "#bdbdbd"


def load_data():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    coords_umap = np.load(DATA / "embeddings_2d.npy")
    tsne_path = DATA / "embeddings_2d_tsne.npy"
    coords_tsne = np.load(tsne_path) if tsne_path.exists() else coords_umap
    ft_path = DATA / "embeddings_2d_ft.npy"
    coords_ft = np.load(ft_path) if ft_path.exists() else coords_umap

    emb     = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms   = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed  = emb / norms

    ft_emb_path = DATA / "embeddings_ft.npy"
    if ft_emb_path.exists():
        ft_emb   = np.load(ft_emb_path).astype(np.float32)
        ft_norms = np.linalg.norm(ft_emb, axis=1, keepdims=True)
        ft_norms[ft_norms == 0] = 1.0
        normed_ft = ft_emb / ft_norms
    else:
        normed_ft = normed

    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    fam_path = DATA / "word_families.csv"
    if fam_path.exists():
        fam = pd.read_csv(fam_path).set_index("word")
        stats = stats.join(fam[["family_core", "family_size"]], how="left")
        stats["family_core"] = stats["family_core"].fillna("")
    comm_path = DATA / "word_communities.csv"
    if comm_path.exists():
        comm = pd.read_csv(comm_path).set_index("word")
        stats = stats.join(comm[["community_id"]], how="left")
        stats["community_id"] = stats["community_id"].fillna(-1).astype(int)
    hmm_path = DATA / "hmm_states.csv"
    if hmm_path.exists():
        hmm_df = pd.read_csv(hmm_path)
        best_hmm = (hmm_df.sort_values("emit_prob", ascending=False)
                    .drop_duplicates("word")
                    .set_index("word")["hmm_state"])
        stats = stats.join(best_hmm.rename("hmm_state"), how="left")
        stats["hmm_state"] = stats["hmm_state"].fillna(-1).astype(int)

    df = pd.DataFrame({
        "word":   words,
        "x_umap": coords_umap[:, 0], "y_umap": coords_umap[:, 1],
        "x_tsne": coords_tsne[:, 0], "y_tsne": coords_tsne[:, 1],
        "x_ft":   coords_ft[:, 0],   "y_ft":   coords_ft[:, 1],
        "x":      coords_umap[:, 0], "y":      coords_umap[:, 1],
    })
    df = df.join(stats, on="word")
    df["log_freq"]           = np.log1p(df["frequency"])
    df["primary_section"]    = df["primary_section"].fillna("Unknown")
    df["primary_language"]    = df["primary_language"].fillna("?") if "primary_language" in df.columns else "?"
    df["dominant_position"]   = df["dominant_position"].fillna("medial") if "dominant_position" in df.columns else "medial"
    df["initial_fraction"]    = df["initial_fraction"].fillna(0.0) if "initial_fraction" in df.columns else 0.0
    df["context_entropy"]     = df["context_entropy"].fillna(0.0) if "context_entropy" in df.columns else 0.0
    df["next_entropy"]        = df["next_entropy"].fillna(0.0)    if "next_entropy"    in df.columns else 0.0
    df["prev_entropy"]        = df["prev_entropy"].fillna(0.0)    if "prev_entropy"    in df.columns else 0.0
    df["community_id"]        = df["community_id"].fillna(-1).astype(int) if "community_id" in df.columns else -1
    df["hmm_state"]           = df["hmm_state"].fillna(-1).astype(int)   if "hmm_state"    in df.columns else -1
    df["mean_folio_position"] = df["mean_folio_position"].fillna(0.5)
    df["rank"]               = df["frequency"].rank(ascending=False)

    prefixes = df["word"].apply(assign_prefix)
    df["prefix_label"] = [p[0] for p in prefixes]
    df["prefix_color"] = [p[1] for p in prefixes]

    lmin, lmax = df["log_freq"].min(), df["log_freq"].max()
    df["dot_size"] = 6 + 14 * (df["log_freq"] - lmin) / (lmax - lmin + 1e-9)
    df = df.reset_index(drop=True)

    word_to_idx = {w: i for i, w in enumerate(words)}
    return df, normed, normed_ft, word_to_idx


DF, NORMED, NORMED_FT, WORD_IDX = load_data()


# ── figure helpers ────────────────────────────────────────────────────────────

def make_hover(df: pd.DataFrame) -> list[str]:
    has_family  = "family_core"   in df.columns
    has_nxt_ent = "next_entropy"  in df.columns
    has_comm    = "community_id"  in df.columns
    has_hmm     = "hmm_state"     in df.columns
    rows = []
    for row in df.itertuples():
        fam = ""
        if has_family and row.family_core:
            fam = f"<br>family: <i>{row.family_core}*</i>"
        if has_comm and row.community_id >= 0:
            fam += f"  comm:{row.community_id}"
        if has_hmm and row.hmm_state >= 0:
            fam += f"  hmm:{row.hmm_state}"
        ent_line = f"ctx ent: {row.context_entropy:.2f}"
        if has_nxt_ent:
            ent_line += (f"  next: {row.next_entropy:.2f}"
                         f"  prev: {row.prev_entropy:.2f}")
        rows.append(
            f"<b>{row.word}</b><br>"
            f"freq: {int(row.frequency)}<br>"
            f"section: {row.primary_section}<br>"
            f"sections seen: {row.sections_seen}<br>"
            f"folio pos: {row.mean_folio_position:.2f}<br>"
            f"prefix: {row.prefix_label}<br>"
            f"language: {row.primary_language}<br>"
            f"line pos: {row.dominant_position} ({row.initial_fraction:.0%} initial)<br>"
            + ent_line + fam
        )
    return rows


HOVER = make_hover(DF)


def base_figure(color_mode: str = "section", show_labels: bool = True,
                projection: str = "umap",
                highlight_words: list[str] | None = None) -> go.Figure:
    df = DF.copy()
    if projection == "tsne":
        xcol, ycol = "x_tsne", "y_tsne"
    elif projection == "ft":
        xcol, ycol = "x_ft", "y_ft"
    else:
        xcol, ycol = "x_umap", "y_umap"
    df["x"] = df[xcol]
    df["y"] = df[ycol]
    highlight_set = set(highlight_words or [])

    traces: list[go.BaseTraceType] = []

    # ── coloured dots ──
    if color_mode == "section":
        for section, color in SECTION_COLORS.items():
            mask = df["primary_section"] == section
            if not mask.any():
                continue
            sub = df[mask]
            sub_hover = [HOVER[i] for i in sub.index]
            traces.append(go.Scatter(
                x=sub["x"], y=sub["y"], mode="markers", name=section,
                marker=dict(color=color, size=sub["dot_size"], opacity=0.80,
                            line=dict(width=0)),
                text=sub_hover, hovertemplate="%{text}<extra></extra>",
                customdata=sub["word"].tolist(),
            ))
    elif color_mode == "frequency":
        traces.append(go.Scatter(
            x=df["x"], y=df["y"], mode="markers", name="frequency",
            marker=dict(color=df["log_freq"], colorscale="Viridis",
                        size=df["dot_size"], opacity=0.80, line=dict(width=0),
                        colorbar=dict(title="log(freq+1)", thickness=12),
                        showscale=True),
            text=HOVER, hovertemplate="%{text}<extra></extra>",
            customdata=df["word"].tolist(),
        ))
    elif color_mode == "position":
        traces.append(go.Scatter(
            x=df["x"], y=df["y"], mode="markers", name="folio position",
            marker=dict(color=df["mean_folio_position"], colorscale="RdYlGn_r",
                        size=df["dot_size"], opacity=0.80, line=dict(width=0),
                        colorbar=dict(title="folio pos", thickness=12),
                        showscale=True),
            text=HOVER, hovertemplate="%{text}<extra></extra>",
            customdata=df["word"].tolist(),
        ))
    elif color_mode == "prefix":
        for label, _, color in PREFIX_RULES:
            mask = df["prefix_label"] == label
            if not mask.any():
                continue
            sub = df[mask]
            sub_hover = [HOVER[i] for i in sub.index]
            traces.append(go.Scatter(
                x=sub["x"], y=sub["y"], mode="markers", name=label,
                marker=dict(color=color, size=sub["dot_size"], opacity=0.80,
                            line=dict(width=0)),
                text=sub_hover, hovertemplate="%{text}<extra></extra>",
                customdata=sub["word"].tolist(),
            ))
    elif color_mode == "language":
        for lang, (color, label) in LANGUAGE_COLORS.items():
            mask = df["primary_language"] == lang
            if not mask.any():
                continue
            sub = df[mask]
            sub_hover = [HOVER[i] for i in sub.index]
            traces.append(go.Scatter(
                x=sub["x"], y=sub["y"], mode="markers", name=label,
                marker=dict(color=color, size=sub["dot_size"], opacity=0.80,
                            line=dict(width=0)),
                text=sub_hover, hovertemplate="%{text}<extra></extra>",
                customdata=sub["word"].tolist(),
            ))
    elif color_mode == "linepos":
        for pos, (color, label) in POSITION_COLORS.items():
            mask = df["dominant_position"] == pos
            if not mask.any():
                continue
            sub = df[mask]
            sub_hover = [HOVER[i] for i in sub.index]
            traces.append(go.Scatter(
                x=sub["x"], y=sub["y"], mode="markers", name=label,
                marker=dict(color=color, size=sub["dot_size"], opacity=0.80,
                            line=dict(width=0)),
                text=sub_hover, hovertemplate="%{text}<extra></extra>",
                customdata=sub["word"].tolist(),
            ))
    elif color_mode == "entropy":
        traces.append(go.Scatter(
            x=df["x"], y=df["y"], mode="markers", name="entropy",
            marker=dict(
                color=df["context_entropy"],
                colorscale="Plasma",
                size=df["dot_size"],
                opacity=0.85,
                line=dict(width=0),
                colorbar=dict(title="context<br>entropy", thickness=12),
                showscale=True,
            ),
            text=HOVER, hovertemplate="%{text}<extra></extra>",
            customdata=df["word"].tolist(),
        ))
    elif color_mode == "next_entropy":
        traces.append(go.Scatter(
            x=df["x"], y=df["y"], mode="markers", name="next entropy",
            marker=dict(
                color=df["next_entropy"],
                colorscale="Magma",
                size=df["dot_size"],
                opacity=0.85,
                line=dict(width=0),
                colorbar=dict(title="next-word<br>entropy", thickness=12),
                showscale=True,
            ),
            text=HOVER, hovertemplate="%{text}<extra></extra>",
            customdata=df["word"].tolist(),
        ))
    elif color_mode == "asymmetry":
        asym = df["next_entropy"] - df["prev_entropy"]
        traces.append(go.Scatter(
            x=df["x"], y=df["y"], mode="markers", name="entropy asymmetry",
            marker=dict(
                color=asym,
                colorscale="RdBu",
                cmid=0,
                size=df["dot_size"],
                opacity=0.85,
                line=dict(width=0),
                colorbar=dict(title="next−prev<br>entropy", thickness=12),
                showscale=True,
            ),
            text=HOVER, hovertemplate="%{text}<extra></extra>",
            customdata=df["word"].tolist(),
        ))
    elif color_mode == "community":
        COMM_PALETTE = [
            "#e53935", "#8e24aa", "#1e88e5", "#00897b",
            "#43a047", "#fb8c00", "#6d4c41", "#757575",
            "#f06292", "#26c6da", "#d4e157", "#ab47bc",
        ]
        if "community_id" not in df.columns:
            # fallback: grey all
            traces.append(go.Scatter(
                x=df["x"], y=df["y"], mode="markers", name="no data",
                marker=dict(color="#bdbdbd", size=df["dot_size"], opacity=0.70,
                            line=dict(width=0)),
                text=HOVER, hovertemplate="%{text}<extra></extra>",
                customdata=df["word"].tolist(),
            ))
        else:
            for cid in sorted(df["community_id"].unique()):
                mask = df["community_id"] == cid
                sub  = df[mask]
                sub_hover = [HOVER[i] for i in sub.index]
                label = f"Community {cid}" if cid >= 0 else "Not in graph"
                color = COMM_PALETTE[cid % len(COMM_PALETTE)] if cid >= 0 else "#bdbdbd"
                traces.append(go.Scatter(
                    x=sub["x"], y=sub["y"], mode="markers", name=label,
                    marker=dict(color=color, size=sub["dot_size"], opacity=0.80,
                                line=dict(width=0)),
                    text=sub_hover, hovertemplate="%{text}<extra></extra>",
                    customdata=sub["word"].tolist(),
                ))
    elif color_mode == "hmm_state":
        HMM_PAL = [
            "#e53935", "#8e24aa", "#1e88e5", "#00897b",
            "#fb8c00", "#6d4c41", "#26c6da", "#43a047",
        ]
        if "hmm_state" not in df.columns:
            traces.append(go.Scatter(
                x=df["x"], y=df["y"], mode="markers", name="no HMM data",
                marker=dict(color="#bdbdbd", size=df["dot_size"], opacity=0.70,
                            line=dict(width=0)),
                text=HOVER, hovertemplate="%{text}<extra></extra>",
                customdata=df["word"].tolist(),
            ))
        else:
            for sid in sorted(df["hmm_state"].unique()):
                mask = df["hmm_state"] == sid
                sub  = df[mask]
                sub_hover = [HOVER[i] for i in sub.index]
                label = f"HMM state {sid}" if sid >= 0 else "unassigned"
                color = HMM_PAL[sid % len(HMM_PAL)] if sid >= 0 else "#bdbdbd"
                traces.append(go.Scatter(
                    x=sub["x"], y=sub["y"], mode="markers", name=label,
                    marker=dict(color=color, size=sub["dot_size"], opacity=0.80,
                                line=dict(width=0)),
                    text=sub_hover, hovertemplate="%{text}<extra></extra>",
                    customdata=sub["word"].tolist(),
                ))

    # ── highlight ring ──
    if highlight_set:
        hmask = df["word"].isin(highlight_set)
        hsub  = df[hmask]
        traces.append(go.Scatter(
            x=hsub["x"], y=hsub["y"], mode="markers+text",
            name="highlighted",
            text=hsub["word"],
            textposition="top center",
            textfont=dict(size=11, color="#c62828"),
            marker=dict(color="rgba(0,0,0,0)", size=hsub["dot_size"] + 8,
                        line=dict(color="#c62828", width=2)),
            hoverinfo="skip", showlegend=False,
        ))

    # ── top-N labels ──
    if show_labels:
        top = df.nsmallest(LABEL_TOP_N, "rank")
        traces.append(go.Scatter(
            x=top["x"], y=top["y"], mode="text",
            text=top["word"],
            textfont=dict(size=9, color="rgba(40,40,40,0.60)"),
            textposition="top center",
            hoverinfo="skip", showlegend=False, name="_labels",
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        plot_bgcolor="white", paper_bgcolor="#fafafa",
        legend=dict(itemsizing="constant", bgcolor="rgba(255,255,255,0.8)"),
        margin=dict(l=10, r=10, t=10, b=10),
        uirevision="static",  # preserve zoom/pan across updates
    )
    return fig


def vector_analogy(pos1: str, neg: str, pos2: str, n: int = N_NEIGHBORS) -> list[dict]:
    """pos1 - neg + pos2 = ? (classic word2vec analogy arithmetic)."""
    missing = [w for w in [pos1, neg, pos2] if w not in WORD_IDX]
    if missing:
        return [], f"Unknown: {', '.join(missing)}"
    query = NORMED[WORD_IDX[pos1]] - NORMED[WORD_IDX[neg]] + NORMED[WORD_IDX[pos2]]
    norm = np.linalg.norm(query)
    if norm == 0:
        return [], "Zero vector result"
    query = query / norm
    sims = NORMED @ query
    ranked = np.argsort(-sims)
    exclude = {pos1, neg, pos2}
    results = []
    for i in ranked:
        w = DF.loc[i, "word"]
        if w in exclude:
            continue
        row = DF[DF["word"] == w].iloc[0]
        results.append({"word": w, "sim": float(sims[i]),
                        "freq": int(row["frequency"]), "section": row["primary_section"]})
        if len(results) >= n:
            break
    return results, ""


def _top_n_sims(normed_matrix: np.ndarray, idx: int, word: str, n: int) -> list[dict]:
    sims = normed_matrix @ normed_matrix[idx]
    ranked = np.argsort(-sims)
    results = []
    for i in ranked:
        w = DF.loc[i, "word"]
        if w == word:
            continue
        row = DF[DF["word"] == w].iloc[0]
        results.append({
            "word": w,
            "sim":  float(sims[i]),
            "freq": int(row["frequency"]),
            "section": row["primary_section"],
        })
        if len(results) >= n:
            break
    return results


def get_neighbors(word: str, n: int = N_NEIGHBORS) -> tuple[list[dict], list[dict]]:
    if word not in WORD_IDX:
        return [], []
    idx = WORD_IDX[word]
    return _top_n_sims(NORMED, idx, word, n), _top_n_sims(NORMED_FT, idx, word, n)


# ── layout ────────────────────────────────────────────────────────────────────

app = dash.Dash(__name__, title="Voynich Embeddings")

app.layout = html.Div([
    # header
    html.Div([
        html.H2("Voynich Manuscript — Word Embedding Explorer",
                style={"margin": "0 0 4px 0", "fontSize": "18px"}),
        html.Span(f"{len(DF):,} words · word2vec + FastText 64d → UMAP / t-SNE",
                  style={"color": "#666", "fontSize": "13px"}),
    ], style={"padding": "12px 16px 8px", "borderBottom": "1px solid #e0e0e0",
              "background": "#fff"}),

    # main body
    html.Div([
        # ── left: controls + scatter ──
        html.Div([
            # controls row
            html.Div([
                html.Label("Color by:", style={"fontWeight": "bold", "marginRight": "6px"}),
                dcc.Dropdown(
                    id="color-mode",
                    options=[
                        {"label": "Section",      "value": "section"},
                        {"label": "Frequency",    "value": "frequency"},
                        {"label": "Folio pos",    "value": "position"},
                        {"label": "EVA prefix",   "value": "prefix"},
                        {"label": "Language A·B", "value": "language"},
                        {"label": "Line position", "value": "linepos"},
                        {"label": "Ctx entropy",  "value": "entropy"},
                        {"label": "Next entropy", "value": "next_entropy"},
                        {"label": "Ent asymmetry","value": "asymmetry"},
                        {"label": "Community",    "value": "community"},
                        {"label": "HMM state",    "value": "hmm_state"},
                    ],
                    value="section", clearable=False,
                    style={"width": "160px", "display": "inline-block", "verticalAlign": "middle"},
                ),
                html.Label("Projection:", style={"fontWeight": "bold",
                                                  "marginLeft": "20px", "marginRight": "6px"}),
                dcc.RadioItems(
                    id="projection",
                    options=[{"label": " UMAP", "value": "umap"},
                             {"label": " t-SNE", "value": "tsne"},
                             {"label": " FastText", "value": "ft"}],
                    value="umap",
                    inline=True,
                    style={"display": "inline-block", "verticalAlign": "middle",
                           "fontSize": "13px"},
                ),
                html.Label("Search:", style={"fontWeight": "bold",
                                             "marginLeft": "20px", "marginRight": "6px"}),
                dcc.Input(id="search-box", type="text", placeholder="type a word…",
                          debounce=True,
                          style={"width": "180px", "padding": "4px 8px",
                                 "border": "1px solid #ccc", "borderRadius": "4px",
                                 "verticalAlign": "middle"}),
                html.Label("Labels:", style={"fontWeight": "bold",
                                             "marginLeft": "20px", "marginRight": "6px"}),
                dcc.Checklist(id="label-toggle", options=[{"label": "on", "value": "on"}],
                              value=["on"], inline=True),
            ], style={"padding": "10px 16px", "background": "#f5f5f5",
                      "borderBottom": "1px solid #e0e0e0", "display": "flex",
                      "alignItems": "center"}),

            dcc.Graph(id="scatter", figure=base_figure(),
                      config={"scrollZoom": True, "displayModeBar": True},
                      style={"height": "calc(100vh - 130px)"}),
        ], style={"flex": "1", "minWidth": 0}),

        # ── right: neighbour panel ──
        html.Div([
            html.H3("Nearest Neighbours", style={"margin": "0 0 4px 0", "fontSize": "15px"}),
            html.Div(id="selected-word",
                     style={"fontWeight": "bold", "fontSize": "16px",
                            "color": "#c62828", "marginBottom": "6px"}),
            html.Div([
                html.Div([
                    html.Div("word2vec", style={"fontSize": "11px", "color": "#888",
                                                "fontWeight": "bold", "marginBottom": "4px"}),
                    html.Div(id="neighbor-table-w2v"),
                ], style={"flex": "1", "minWidth": 0, "paddingRight": "6px"}),
                html.Div([
                    html.Div("FastText", style={"fontSize": "11px", "color": "#1565c0",
                                                "fontWeight": "bold", "marginBottom": "4px"}),
                    html.Div(id="neighbor-table-ft"),
                ], style={"flex": "1", "minWidth": 0, "paddingLeft": "6px",
                          "borderLeft": "1px solid #eee"}),
            ], style={"display": "flex", "marginBottom": "16px"}),

            html.Hr(style={"margin": "12px 0"}),
            html.H3("Vector Analogy", style={"margin": "0 0 6px 0", "fontSize": "15px"}),
            html.Div("A − B + C = ?", style={"color": "#888", "fontSize": "12px",
                                              "marginBottom": "8px"}),
            *[dcc.Input(id=f"analogy-{k}", type="text", placeholder=p, debounce=True,
                        style={"width": "100%", "marginBottom": "6px", "padding": "4px 6px",
                               "border": "1px solid #ccc", "borderRadius": "4px",
                               "boxSizing": "border-box"})
              for k, p in [("a", "A  (positive)"), ("b", "B  (subtract)"), ("c", "C  (positive)")]],
            html.Div(id="analogy-result"),
        ], style={
            "width": "290px", "flexShrink": "0",
            "padding": "16px 12px",
            "background": "#fff",
            "borderLeft": "1px solid #e0e0e0",
            "overflowY": "auto",
            "height": "calc(100vh - 56px)",
        }),
    ], style={"display": "flex", "flex": "1", "minHeight": 0}),

], style={"display": "flex", "flexDirection": "column",
          "height": "100vh", "fontFamily": "sans-serif"})


# ── callbacks ─────────────────────────────────────────────────────────────────

def _neighbor_rows(neighbors: list[dict]) -> list:
    if not neighbors:
        return [html.Span("—", style={"color": "#aaa", "fontSize": "12px"})]
    return [
        html.Div([
            html.Span(f"{i+1}. ", style={"color": "#999", "fontSize": "11px"}),
            html.Span(n["word"], style={"fontWeight": "bold", "fontSize": "12px",
                                        "marginRight": "4px"}),
            html.Span(f"{n['sim']:.3f}", style={"color": "#555", "fontSize": "11px"}),
            html.Br(),
            html.Span(n["section"], style={"color": "#888", "fontSize": "10px"}),
        ], style={"marginBottom": "6px", "paddingBottom": "6px",
                  "borderBottom": "1px solid #f0f0f0"})
        for i, n in enumerate(neighbors)
    ]


@app.callback(
    Output("scatter", "figure"),
    Output("selected-word", "children"),
    Output("neighbor-table-w2v", "children"),
    Output("neighbor-table-ft", "children"),
    Output("analogy-result", "children"),
    Input("scatter", "clickData"),
    Input("color-mode", "value"),
    Input("projection", "value"),
    Input("search-box", "value"),
    Input("label-toggle", "value"),
    Input("analogy-a", "value"),
    Input("analogy-b", "value"),
    Input("analogy-c", "value"),
)
def update(click_data, color_mode, projection, search_term, label_toggle, ana_a, ana_b, ana_c):
    show_labels = "on" in (label_toggle or [])

    # resolve active word: search takes priority over click
    active_word = None
    if search_term and search_term.strip():
        w = search_term.strip().lower()
        if w in WORD_IDX:
            active_word = w
    if active_word is None and click_data:
        pts = click_data.get("points", [])
        if pts and "customdata" in pts[0]:
            active_word = pts[0]["customdata"]

    # nearest neighbours (word2vec + FastText in parallel)
    highlight, word_label = [], ""
    nb_w2v = html.Span("Click a word or search above.", style={"color": "#aaa", "fontSize": "12px"})
    nb_ft  = html.Span("", style={})
    if active_word:
        neighbors_w2v, neighbors_ft = get_neighbors(active_word)
        highlight  = [active_word] + [n["word"] for n in neighbors_w2v]
        word_label = active_word
        nb_w2v = _neighbor_rows(neighbors_w2v)
        nb_ft  = _neighbor_rows(neighbors_ft)

    # vector analogy
    analogy_content = html.Span("Fill A, B, C above.", style={"color": "#aaa", "fontSize": "12px"})
    if ana_a and ana_b and ana_c:
        results, err = vector_analogy(ana_a.strip().lower(),
                                      ana_b.strip().lower(),
                                      ana_c.strip().lower())
        if err:
            analogy_content = html.Span(err, style={"color": "#e53935", "fontSize": "12px"})
        else:
            analogy_content = html.Div([
                html.Div(f"{ana_a} − {ana_b} + {ana_c} =",
                         style={"fontStyle": "italic", "color": "#555",
                                "fontSize": "12px", "marginBottom": "6px"}),
                *[html.Div([
                    html.Span(f"{i+1}. ", style={"color": "#999", "fontSize": "12px"}),
                    html.Span(r["word"], style={"fontWeight": "bold", "marginRight": "6px"}),
                    html.Span(f"{r['sim']:.3f}", style={"color": "#555", "fontSize": "12px"}),
                ], style={"marginBottom": "4px"}) for i, r in enumerate(results[:8])]
            ])

    fig = base_figure(color_mode=color_mode, show_labels=show_labels,
                      projection=projection or "umap",
                      highlight_words=highlight or None)
    return fig, word_label, nb_w2v, nb_ft, analogy_content


if __name__ == "__main__":
    print("Starting Voynich Embedding Explorer at http://127.0.0.1:8050")
    app.run(debug=False, host="127.0.0.1", port=8050)
