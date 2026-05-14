"""
Pairwise section distance matrix across multiple metrics.

Computes how similar / different each pair of manuscript sections is,
measured by six independent signals:

  1. Embedding centroid cosine distance  (word2vec mean vector per section)
  2. FastText centroid cosine distance
  3. Vocabulary Jaccard dissimilarity    (shared word types / union)
  4. Word-length distribution distance   (KL divergence of length histograms)
  5. Character unigram KL divergence     (char frequency profiles)
  6. Initial-fraction distribution distance (line-position behaviour)

Outputs a 7×7 heatmap for each metric and a combined rank-correlation
summary showing which sections are most/least similar overall.

Usage:  python3 section_distance.py
Output: section_distance.html
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")

SECTIONS = ["Herbal", "Balneological", "Stars", "Zodiac",
            "Cosmological", "Text-only", "Unknown"]
EVA_CHARS = list("acdefghiklmnopqrstvxyz")


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    emb = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed_w2v = emb / norms

    normed_ft = None
    ft_path = DATA / "embeddings_ft.npy"
    if ft_path.exists():
        ft = np.load(ft_path).astype(np.float32)
        ft_norms = np.linalg.norm(ft, axis=1, keepdims=True)
        ft_norms[ft_norms == 0] = 1.0
        normed_ft = ft / ft_norms

    stats  = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    meta   = pd.read_csv(DATA / "metadata.csv")
    return words_ordered, normed_w2v, normed_ft, stats, meta


def section_word_sets(meta: pd.DataFrame) -> dict[str, set]:
    """All unique words that appear at least once in each section."""
    groups: dict[str, set] = {s: set() for s in SECTIONS}
    for sec, grp in meta.groupby("section"):
        if sec in groups:
            groups[sec].update(grp["word"].dropna().unique())
    return groups


def embedding_centroid(section: str, word_sets: dict,
                       word_idx: dict, normed: np.ndarray) -> np.ndarray:
    ws = word_sets.get(section, set())
    indices = [word_idx[w] for w in ws if w in word_idx]
    if not indices:
        return np.zeros(normed.shape[1])
    c = normed[indices].mean(axis=0)
    n = np.linalg.norm(c)
    return c / n if n > 0 else c


def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.dot(a, b))


def jaccard_dist(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    return 1.0 - len(set_a & set_b) / len(set_a | set_b)


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def symmetric_kl(p: np.ndarray, q: np.ndarray) -> float:
    return (kl_divergence(p, q) + kl_divergence(q, p)) / 2


def length_histogram(section: str, meta: pd.DataFrame) -> np.ndarray:
    sub = meta[meta["section"] == section]["word"].dropna()
    lengths = sub.str.len()
    hist = np.zeros(16)
    for ln in lengths:
        if 1 <= ln <= 15:
            hist[ln] += 1
    return hist


def char_histogram(section: str, meta: pd.DataFrame) -> np.ndarray:
    sub = meta[meta["section"] == section]["word"].dropna()
    char_idx = {c: i for i, c in enumerate(EVA_CHARS)}
    hist = np.zeros(len(EVA_CHARS))
    for w in sub:
        for c in str(w):
            if c in char_idx:
                hist[char_idx[c]] += 1
    return hist


def init_fraction_hist(section: str, stats: pd.DataFrame) -> np.ndarray:
    sub = stats[stats["primary_section"] == section]["initial_fraction"].dropna()
    bins = np.linspace(0, 1, 11)
    hist, _ = np.histogram(sub, bins=bins)
    return hist.astype(float)


def build_distance_matrices(sections: list, word_idx: dict,
                             normed_w2v: np.ndarray,
                             normed_ft, word_sets: dict,
                             meta: pd.DataFrame, stats: pd.DataFrame
                             ) -> dict[str, np.ndarray]:
    n = len(sections)

    # precompute centroids
    centroids_w2v = {s: embedding_centroid(s, word_sets, word_idx, normed_w2v)
                     for s in sections}
    centroids_ft = {}
    if normed_ft is not None:
        centroids_ft = {s: embedding_centroid(s, word_sets, word_idx, normed_ft)
                        for s in sections}

    len_hists  = {s: length_histogram(s, meta)  for s in sections}
    char_hists = {s: char_histogram(s, meta)     for s in sections}
    init_hists = {s: init_fraction_hist(s, stats) for s in sections}

    mats: dict[str, np.ndarray] = {
        "Embedding (w2v)":  np.zeros((n, n)),
        "Embedding (FT)":   np.zeros((n, n)),
        "Vocab Jaccard":    np.zeros((n, n)),
        "Length KL":        np.zeros((n, n)),
        "Char KL":          np.zeros((n, n)),
        "Init-frac KL":     np.zeros((n, n)),
    }

    for i, si in enumerate(sections):
        for j, sj in enumerate(sections):
            if i == j:
                continue
            mats["Embedding (w2v)"][i, j] = cosine_dist(centroids_w2v[si], centroids_w2v[sj])
            if normed_ft is not None:
                mats["Embedding (FT)"][i, j] = cosine_dist(centroids_ft[si], centroids_ft[sj])
            mats["Vocab Jaccard"][i, j]  = jaccard_dist(word_sets[si], word_sets[sj])
            mats["Length KL"][i, j]      = symmetric_kl(len_hists[si], len_hists[sj])
            mats["Char KL"][i, j]        = symmetric_kl(char_hists[si], char_hists[sj])
            mats["Init-frac KL"][i, j]   = symmetric_kl(init_hists[si], init_hists[sj])

    if normed_ft is None:
        del mats["Embedding (FT)"]

    return mats


def build_figure(sections: list, mats: dict[str, np.ndarray]) -> go.Figure:
    metric_names = list(mats.keys())
    n_metrics = len(metric_names)
    cols = 3
    rows = math.ceil(n_metrics / cols)

    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=metric_names,
        vertical_spacing=0.14,
        horizontal_spacing=0.06,
    )

    for k, (name, mat) in enumerate(mats.items()):
        r = k // cols + 1
        c = k  % cols + 1
        fig.add_trace(go.Heatmap(
            z=mat, x=sections, y=sections,
            colorscale="RdYlGn_r",
            showscale=(k == 0),
            colorbar=dict(x=1.02, len=0.45, title="dist"),
            hovertemplate=(
                f"{name}<br>"
                "%{y} vs %{x}<br>"
                "dist=%{z:.4f}<extra></extra>"
            ),
            zmin=0,
        ), row=r, col=c)

    fig.update_layout(
        title="Pairwise section distances across six independent metrics",
        width=1300, height=300 * rows + 100,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=60, t=80, b=60),
    )
    fig.update_xaxes(tickfont=dict(size=8), tickangle=30)
    fig.update_yaxes(tickfont=dict(size=8))
    return fig


def print_summary(sections: list, mats: dict[str, np.ndarray]):
    print(f"\nPairwise section distance matrices\n")
    for name, mat in mats.items():
        print(f"  {name}:")
        hdr = f"  {'':>16}" + "".join(f"  {s[:7]:>8}" for s in sections)
        print(hdr)
        for i, si in enumerate(sections):
            row_str = f"  {si:<16}" + "".join(f"  {mat[i,j]:>8.4f}" for j in range(len(sections)))
            print(row_str)
        print()

    # most similar pair per metric
    print("  Most similar section pair per metric:")
    for name, mat in mats.items():
        tmp = mat.copy()
        np.fill_diagonal(tmp, np.inf)
        i, j = np.unravel_index(tmp.argmin(), tmp.shape)
        print(f"    {name:<22}  {sections[i]} ↔ {sections[j]}  ({tmp[i,j]:.4f})")

    print("\n  Most distant section pair per metric:")
    for name, mat in mats.items():
        i, j = np.unravel_index(mat.argmax(), mat.shape)
        print(f"    {name:<22}  {sections[i]} ↔ {sections[j]}  ({mat[i,j]:.4f})")


def main():
    print("Loading data…")
    words_ordered, normed_w2v, normed_ft, stats, meta = load()
    word_idx = {w: i for i, w in enumerate(words_ordered)}

    present_sections = [s for s in SECTIONS
                        if s in stats["primary_section"].values]
    word_sets = section_word_sets(meta)

    print("Computing distance matrices…")
    mats = build_distance_matrices(
        present_sections, word_idx,
        normed_w2v, normed_ft, word_sets, meta, stats
    )

    print_summary(present_sections, mats)

    print("Building figure…")
    fig = build_figure(present_sections, mats)
    out = "section_distance.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
