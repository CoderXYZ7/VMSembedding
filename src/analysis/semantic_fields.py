"""
Semantic field dendrogram for the Voynich Manuscript.

Hierarchically clusters the top-N vocabulary words by their word2vec embedding
(Ward linkage on cosine distance), producing a dendrogram that reveals the
latent semantic field structure — which words the model groups together, and
whether those clusters align with section labels or EVA morphological class.

Also:
  1. Cuts the dendrogram at K=12 flat clusters and shows the top words per cluster
  2. Projects the same clustering onto the UMAP 2D scatter for cross-reference
  3. Builds a condensed distance matrix heatmap (reordered by dendrogram)

Parameters:
  TOP_N = 200   top words by frequency for the dendrogram
  K     = 12    flat-cluster cut

Output: semantic_fields.html   data/semantic_clusters.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline
import plotly.figure_factory as ff

DATA  = Path("data")
TOP_N = 200
K     = 12

SECTION_COLORS = {
    "Herbal":        "#2e7d32",
    "Balneological": "#1565c0",
    "Stars":         "#f57f17",
    "Zodiac":        "#6a1b9a",
    "Cosmological":  "#880e4f",
    "Text-only":     "#00838f",
    "Unknown":       "#78909c",
}
CLUSTER_PALETTE = [
    "#1565c0","#e53935","#2e7d32","#f57f17","#6a1b9a",
    "#00838f","#880e4f","#4e342e","#37474f","#ad1457",
    "#00695c","#558b2f",
]


def load():
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}
    emb = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = emb / norms
    coords_2d = np.load(DATA / "embeddings_2d.npy")
    return stats, words_ordered, word_idx, normed, coords_2d


def top_words(stats: pd.DataFrame, words_ordered: list,
              word_idx: dict, n: int) -> tuple:
    top = stats.nlargest(n, "frequency")
    sel_words = [w for w in top.index if w in word_idx][:n]
    return sel_words


def cosine_dist_matrix(vecs: np.ndarray) -> np.ndarray:
    sims = vecs @ vecs.T
    np.clip(sims, -1.0, 1.0, out=sims)
    return 1.0 - sims


def build_figure(sel_words: list, vecs: np.ndarray, stats: pd.DataFrame,
                 coords_2d: np.ndarray, word_idx: dict,
                 cluster_labels: np.ndarray, Z: np.ndarray) -> go.Figure:

    sections = [stats.loc[w, "primary_section"] if w in stats.index
                else "Unknown" for w in sel_words]
    sec_colors = [SECTION_COLORS.get(s, "#aaa") for s in sections]
    cl_colors  = [CLUSTER_PALETTE[l % len(CLUSTER_PALETTE)]
                  for l in cluster_labels]

    # ── dendrogram (via ff) ─────────────────────────────────────────────────
    # plotly ff.create_dendrogram uses its own linkage internally;
    # pass pre-computed vecs and cosine metric
    fig_dend = ff.create_dendrogram(
        vecs,
        labels=sel_words,
        linkagefun=lambda x: linkage(x, method="ward"),
        color_threshold=0,          # single colour; we'll not colour by cluster here
        colorscale=["#1565c0"] * 8,
    )
    dend_traces = fig_dend.data
    dend_layout = fig_dend.layout

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            f"Hierarchical dendrogram — top {TOP_N} words (Ward / cosine)",
            f"UMAP 2D colored by semantic cluster (K={K})",
            f"Pairwise cosine distance (dendrogram order)",
            f"Cluster summary: top words per cluster",
        ],
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
        specs=[[{"type":"xy"},{"type":"xy"}],
               [{"type":"xy"},{"type":"table"}]],
    )

    # ── add dendrogram traces ────────────────────────────────────────────────
    for tr in dend_traces:
        tr.showlegend = False
        fig.add_trace(tr, row=1, col=1)

    # ── UMAP colored by cluster ──────────────────────────────────────────────
    for cl in range(K):
        mask = cluster_labels == cl
        cl_words = [w for w, m in zip(sel_words, mask) if m]
        x_vals = [coords_2d[word_idx[w], 0] for w in cl_words if w in word_idx]
        y_vals = [coords_2d[word_idx[w], 1] for w in cl_words if w in word_idx]
        fig.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="markers+text",
            text=cl_words if len(cl_words) <= 8 else [""]*len(cl_words),
            textfont=dict(size=8),
            textposition="top center",
            name=f"Cluster {cl+1}",
            marker=dict(color=CLUSTER_PALETTE[cl % len(CLUSTER_PALETTE)],
                        size=8, opacity=0.8),
            hovertemplate=f"Cluster {cl+1}: %{{text}}<extra></extra>",
        ), row=1, col=2)

    # ── distance matrix heatmap (dendrogram leaf order) ─────────────────────
    # reorder words by dendrogram leaf order
    leaf_order = list(fig_dend.layout.xaxis.tickvals or range(len(sel_words)))
    # ff dendrogram x-axis goes 5,15,25,... → indices 0,1,2,...
    order = [int(v / 10) for v in sorted(leaf_order)]
    # fallback if order is wrong length
    if len(order) != len(sel_words):
        order = list(range(len(sel_words)))
    dist_mat = cosine_dist_matrix(vecs)
    dist_ord  = dist_mat[np.ix_(order, order)]
    ord_words = [sel_words[i] for i in order]
    fig.add_trace(go.Heatmap(
        z=dist_ord,
        x=ord_words, y=ord_words,
        colorscale="Blues",
        reversescale=True,
        colorbar=dict(x=0.47, len=0.42, title="cos dist"),
        hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        showscale=True,
    ), row=2, col=1)

    # ── cluster summary table ────────────────────────────────────────────────
    rows_tab = []
    for cl in range(K):
        mask = cluster_labels == cl
        cl_words = [w for w, m in zip(sel_words, mask) if m]
        secs = [stats.loc[w, "primary_section"] if w in stats.index
                else "Unknown" for w in cl_words]
        from collections import Counter
        dom_sec = Counter(secs).most_common(1)[0][0] if secs else "?"
        top6 = ", ".join(cl_words[:6])
        rows_tab.append([f"Cluster {cl+1}", str(len(cl_words)), dom_sec, top6])
    col_vals = list(zip(*rows_tab)) if rows_tab else [[], [], [], []]
    fig.add_trace(go.Table(
        header=dict(values=["Cluster","Size","Dom. section","Top words"],
                    fill_color="#263238", font_color="white", align="left"),
        cells=dict(values=list(col_vals),
                   align="left", font_size=11),
    ), row=2, col=2)

    fig.update_layout(
        title=f"Semantic field clustering — top {TOP_N} words, Ward linkage, K={K}",
        width=1500, height=950,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        showlegend=True,
        legend=dict(orientation="v", x=1.01, font_size=10),
    )
    fig.update_xaxes(showticklabels=False, row=2, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=1)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=1, col=2)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=1, col=2)
    # dendrogram axes from ff
    fig.update_xaxes(showticklabels=True, tickfont=dict(size=7),
                     tickangle=90, row=1, col=1)
    fig.update_yaxes(title_text="linkage distance", row=1, col=1)
    return fig


def main():
    print("Loading data…")
    stats, words_ordered, word_idx, normed, coords_2d = load()

    print(f"Selecting top {TOP_N} words by frequency…")
    sel_words = top_words(stats, words_ordered, word_idx, TOP_N)
    vecs = normed[[word_idx[w] for w in sel_words]]
    print(f"  {len(sel_words)} words selected")

    print("Computing cosine distance matrix…")
    dist_mat = cosine_dist_matrix(vecs)

    print("Ward linkage clustering…")
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="ward")

    print(f"Cutting dendrogram at K={K} flat clusters…")
    cluster_labels = fcluster(Z, K, criterion="maxclust") - 1  # 0-indexed

    print(f"\nCluster breakdown (top 6 words each):")
    for cl in range(K):
        mask = cluster_labels == cl
        cl_words = [w for w, m in zip(sel_words, mask) if m]
        secs = [stats.loc[w, "primary_section"] if w in stats.index
                else "Unknown" for w in cl_words]
        from collections import Counter
        dom_sec = Counter(secs).most_common(1)[0][0] if secs else "?"
        print(f"  Cluster {cl+1:>2} (n={sum(mask):>3}, dom={dom_sec:<16}): "
              f"{', '.join(cl_words[:6])}")

    # save cluster assignments
    out_df = pd.DataFrame({
        "word":    sel_words,
        "cluster": cluster_labels,
        "section": [stats.loc[w, "primary_section"] if w in stats.index
                    else "Unknown" for w in sel_words],
    })
    out_df.to_csv(DATA / "semantic_clusters.csv", index=False)
    print(f"\nSaved → {DATA / 'semantic_clusters.csv'}")

    print("Building figure…")
    fig = build_figure(sel_words, vecs, stats, coords_2d, word_idx,
                       cluster_labels, Z)
    out = "semantic_fields.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
