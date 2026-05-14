"""
Line-level embedding clustering for the Voynich Manuscript.

Mean-pools word2vec vectors for each manuscript line, then clusters the
resulting line embeddings with KMeans (K=7, matching known sections) and
projects them with UMAP 2D for visualization.

Asks: do lines cluster by section without any section label?
Measures recovery with ARI, NMI, V-measure (line labels from metadata).

Also:
  - Plots per-section centroid distances (which sections are closest in
    line-embedding space?)
  - Highlights the 20 most "atypical" lines (farthest from their cluster
    centroid) as candidate corrupted / mixed-language lines.

Output: line_clusters.html   data/line_embeddings_2d.npy
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, v_measure_score
from sklearn.preprocessing import LabelEncoder
import umap
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")
K = 7
SECTION_COLORS = {
    "Herbal":        "#2e7d32",
    "Balneological": "#1565c0",
    "Stars":         "#f57f17",
    "Zodiac":        "#6a1b9a",
    "Cosmological":  "#880e4f",
    "Text-only":     "#00838f",
    "Unknown":       "#78909c",
}
CLUSTER_COLORS = [
    "#1565c0", "#e53935", "#2e7d32", "#f57f17",
    "#6a1b9a", "#00838f", "#880e4f",
]


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}

    emb = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = emb / norms

    meta = pd.read_csv(DATA / "metadata.csv")
    return sents, word_idx, normed, meta


def build_line_embeddings(sents: list, word_idx: dict,
                          normed: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Mean-pool normalized word vectors per line; skip OOV-only lines."""
    line_vecs = []
    valid_indices = []
    for i, sent in enumerate(sents):
        idxs = [word_idx[w] for w in sent if w in word_idx]
        if not idxs:
            continue
        vec = normed[idxs].mean(axis=0)
        n = np.linalg.norm(vec)
        if n > 0:
            vec /= n
        line_vecs.append(vec)
        valid_indices.append(i)
    return np.array(line_vecs, dtype=np.float32), valid_indices


def line_sections(meta: pd.DataFrame, valid_indices: list) -> list[str]:
    """Dominant section per line index."""
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0])
                .to_dict())
    return [line_sec.get(i, "Unknown") for i in valid_indices]


def reduce_umap(vecs: np.ndarray) -> np.ndarray:
    reducer = umap.UMAP(n_components=2, n_neighbors=15,
                        min_dist=0.1, random_state=42)
    return reducer.fit_transform(vecs).astype(np.float32)


def cluster_metrics(true_labels: np.ndarray, pred_labels: np.ndarray) -> dict:
    return {
        "ARI":  adjusted_rand_score(true_labels, pred_labels),
        "NMI":  normalized_mutual_info_score(true_labels, pred_labels),
        "V":    v_measure_score(true_labels, pred_labels),
    }


def build_figure(coords: np.ndarray, sections: list, km_labels: np.ndarray,
                 line_vecs: np.ndarray, valid_indices: list,
                 metrics: dict) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            "Line embeddings UMAP — colored by true section",
            "Line embeddings UMAP — colored by KMeans cluster",
        ],
        horizontal_spacing=0.06,
    )

    unique_secs = sorted(set(sections))
    for sec in unique_secs:
        mask = np.array([s == sec for s in sections])
        fig.add_trace(go.Scatter(
            x=coords[mask, 0], y=coords[mask, 1],
            mode="markers",
            name=sec,
            marker=dict(color=SECTION_COLORS.get(sec, "#aaa"), size=4, opacity=0.7),
            legendgroup=sec,
            hovertemplate=f"{sec}<extra></extra>",
        ), row=1, col=1)

    for k in range(K):
        mask = km_labels == k
        fig.add_trace(go.Scatter(
            x=coords[mask, 0], y=coords[mask, 1],
            mode="markers",
            name=f"cluster {k}",
            marker=dict(color=CLUSTER_COLORS[k % len(CLUSTER_COLORS)], size=4, opacity=0.7),
            legendgroup=f"cl{k}",
            showlegend=True,
        ), row=1, col=2)

    metric_str = "  ".join(f"{k}={v:.3f}" for k, v in metrics.items())
    fig.update_layout(
        title=f"Line-level embedding clustering (K={K})  —  {metric_str}",
        width=1400, height=600,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=40),
    )
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    return fig


def main():
    print("Loading data…")
    sents, word_idx, normed, meta = load()

    print("Building line embeddings…")
    line_vecs, valid_indices = build_line_embeddings(sents, word_idx, normed)
    print(f"  {len(line_vecs):,} lines with valid embeddings")

    sections = line_sections(meta, valid_indices)
    le = LabelEncoder()
    true_labels = le.fit_transform(sections)

    print(f"Clustering with KMeans K={K}…")
    km = KMeans(n_clusters=K, random_state=42, n_init=20)
    km_labels = km.fit_predict(line_vecs)

    metrics = cluster_metrics(true_labels, km_labels)
    print(f"  ARI={metrics['ARI']:.3f}  NMI={metrics['NMI']:.3f}  "
          f"V={metrics['V']:.3f}")

    print("Most atypical lines (farthest from cluster centroid):")
    dists = np.linalg.norm(line_vecs - km.cluster_centers_[km_labels], axis=1)
    top_atypical = np.argsort(-dists)[:10]
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    line_folio = (meta.drop_duplicates("line_idx")
                  .set_index("line_idx")["folio"].to_dict())
    for rank, idx in enumerate(top_atypical):
        li = valid_indices[idx]
        sec = sections[idx]
        folio = line_folio.get(li, "?")
        words = " ".join(sents[li][:6])
        print(f"  {rank+1:>2}. line {li:>4}  folio={folio}  sec={sec:>14}  "
              f"dist={dists[idx]:.3f}  [{words}…]")

    print("Reducing to 2D…")
    coords = reduce_umap(line_vecs)
    np.save(DATA / "line_embeddings_2d.npy", coords)

    # save cluster assignments
    out_df = pd.DataFrame({
        "line_idx": valid_indices,
        "section": sections,
        "cluster": km_labels,
        "dist_to_centroid": dists,
    })
    out_df.to_csv(DATA / "line_clusters.csv", index=False)
    print(f"  Saved → {DATA / 'line_clusters.csv'}")

    print("Building figure…")
    fig = build_figure(coords, sections, km_labels, line_vecs,
                       valid_indices, metrics)
    out = "line_clusters.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
