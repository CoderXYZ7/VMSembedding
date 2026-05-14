"""
Pairwise folio similarity matrix for the Voynich Manuscript.

Computes folio-level SIF-weighted mean embeddings, then builds:
  1. Pairwise cosine similarity matrix (folios × folios), reordered by
     hierarchical clustering (Ward linkage on cosine distance)
  2. Clustered heatmap with section colour annotations
  3. Top-K most similar and most dissimilar folio pairs table
  4. Folio similarity dendrogram (Ward/cosine)
  5. Per-section average cross-folio cosine (block means)
  6. Folio-vs-folio similarity histogram split by same-section vs cross-section

Output: folio_similarity_matrix.html   data/folio_sim_matrix.csv
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline
import plotly.figure_factory as ff

DATA = Path("data")
A    = 1e-3   # SIF smoothing

SECTION_COLORS = {
    "Herbal":        "#2e7d32",
    "Balneological": "#1565c0",
    "Stars":         "#f57f17",
    "Zodiac":        "#6a1b9a",
    "Cosmological":  "#880e4f",
    "Text-only":     "#00838f",
    "Unknown":       "#78909c",
}
SECTIONS = list(SECTION_COLORS.keys())


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}
    emb = np.load(DATA / "embeddings.npy").astype(np.float32)
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    return words_ordered, word_idx, emb, sents, meta


def unigram_probs(sents):
    cnt = Counter(w for sent in sents for w in sent)
    total = sum(cnt.values())
    return {w: v / total for w, v in cnt.items()}


def sif_folio_embeddings(sents, meta, word_idx, emb, p_word):
    """SIF-weighted mean embedding per folio."""
    line_fol = (meta.drop_duplicates("line_idx")
                .set_index("line_idx")["folio"].to_dict())
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    folio_vecs: dict[str, list] = {}
    folio_sec:  dict[str, str]  = {}
    folio_tokens: dict[str, int] = {}
    for i, sent in enumerate(sents):
        if not sent:
            continue
        fol = line_fol.get(i, "?")
        sec = line_sec.get(i, "Unknown")
        weights, vecs = [], []
        for w in sent:
            if w not in word_idx:
                continue
            p = p_word.get(w, 1e-9)
            weights.append(A / (A + p))
            vecs.append(emb[word_idx[w]])
        if not vecs:
            continue
        wts = np.array(weights, dtype=np.float32)
        wts /= wts.sum()
        vec = (wts[:, None] * np.array(vecs)).sum(axis=0)
        folio_vecs.setdefault(fol, []).append(vec)
        folio_sec[fol]  = sec
        folio_tokens[fol] = folio_tokens.get(fol, 0) + len(sent)
    # average lines per folio and L2-normalise
    result = {}
    for fol, vlist in folio_vecs.items():
        v = np.mean(vlist, axis=0)
        n = np.linalg.norm(v)
        if n > 0:
            v /= n
        result[fol] = v
    folio_sorted = sorted(result.keys())
    mat = np.array([result[f] for f in folio_sorted], dtype=np.float32)
    secs = [folio_sec.get(f, "Unknown") for f in folio_sorted]
    tokens = [folio_tokens.get(f, 0) for f in folio_sorted]
    return folio_sorted, mat, secs, tokens


def remove_pc(mat: np.ndarray, n: int = 1) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(n_components=n, random_state=42)
    svd.fit(mat)
    out = mat.copy()
    for pc in svd.components_:
        out = out - (out @ pc[:, None]) * pc[None, :]
    return out


def cosine_sim_matrix(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = mat / norms
    return normed @ normed.T


def build_figure(folios: list, sim: np.ndarray, secs: list,
                 tokens: list, order: list) -> go.Figure:
    n = len(folios)

    # reordered labels
    folios_r = [folios[i] for i in order]
    secs_r   = [secs[i]   for i in order]
    sim_r    = sim[np.ix_(order, order)]

    # top similar / dissimilar pairs
    ui, uj = np.triu_indices(n, k=1)
    vals = sim[ui, uj]
    top_sim_idx  = np.argsort(-vals)[:15]
    top_dis_idx  = np.argsort(vals)[:15]

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Pairwise folio cosine similarity (Ward-clustered)",
            "Top-15 most similar folio pairs",
            "Per-section block mean similarity",
            "Same-section vs cross-section cosine distribution",
            "Folio token count (embedding reliability)",
            "Top-15 most dissimilar folio pairs",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
        specs=[
            [{"type": "xy"},    {"type": "table"}],
            [{"type": "xy"},    {"type": "xy"}],
            [{"type": "xy"},    {"type": "table"}],
        ],
    )

    # ── similarity heatmap ────────────────────────────────────────────────────
    fig.add_trace(go.Heatmap(
        z=sim_r,
        x=folios_r, y=folios_r,
        colorscale="RdBu",
        zmid=0,
        colorbar=dict(x=0.44, len=0.30, title="cosine"),
        hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        showscale=True,
    ), row=1, col=1)

    # ── top similar pairs table ───────────────────────────────────────────────
    fa = [folios[ui[k]] for k in top_sim_idx]
    fb = [folios[uj[k]] for k in top_sim_idx]
    sv = [f"{vals[k]:.4f}" for k in top_sim_idx]
    sa = [secs[ui[k]] for k in top_sim_idx]
    sb = [secs[uj[k]] for k in top_sim_idx]
    sp = [f"{x}|{y}" for x, y in zip(sa, sb)]
    fig.add_trace(go.Table(
        header=dict(values=["Folio A", "Folio B", "Cosine", "Sections"],
                    fill_color="#263238", font_color="white",
                    align="left", font_size=9),
        cells=dict(values=[fa, fb, sv, sp], align="left", font_size=8),
    ), row=1, col=2)

    # ── block means per section ───────────────────────────────────────────────
    sec_list = [s for s in SECTIONS if s in set(secs)]
    sec_idx = {s: [i for i, x in enumerate(secs) if x == s] for s in sec_list}
    block_means = np.zeros((len(sec_list), len(sec_list)))
    for i, si in enumerate(sec_list):
        for j, sj in enumerate(sec_list):
            idxs_i = sec_idx[si]
            idxs_j = sec_idx[sj]
            if not idxs_i or not idxs_j:
                block_means[i, j] = float("nan")
                continue
            sub = sim[np.ix_(idxs_i, idxs_j)]
            if i == j:
                tri = np.triu(sub, k=1)
                cnt = (len(idxs_i) * (len(idxs_i) - 1)) // 2
                block_means[i, j] = tri.sum() / max(cnt, 1)
            else:
                block_means[i, j] = sub.mean()
    fig.add_trace(go.Heatmap(
        z=block_means,
        x=sec_list, y=sec_list,
        colorscale="Blues",
        colorbar=dict(x=0.97, len=0.28, title="mean cos"),
        hovertemplate="%{y}↔%{x}: %{z:.3f}<extra></extra>",
        showscale=True,
    ), row=2, col=1)

    # ── same-section vs cross-section distribution ────────────────────────────
    same_vals, cross_vals = [], []
    for k in range(len(ui)):
        v = float(vals[k])
        if secs[ui[k]] == secs[uj[k]]:
            same_vals.append(v)
        else:
            cross_vals.append(v)
    for label, arr, color in [("same section", same_vals, "#1565c0"),
                               ("cross section", cross_vals, "#e53935")]:
        if not arr:
            continue
        counts, edges = np.histogram(arr, bins=50, range=(-0.5, 1.0))
        centers = (edges[:-1] + edges[1:]) / 2
        fig.add_trace(go.Scatter(
            x=centers, y=counts, mode="lines", name=label,
            line=dict(color=color, width=2),
            fill="tozeroy", opacity=0.4,
            hovertemplate=f"{label}: cos=%{{x:.2f}} n=%{{y}}<extra></extra>",
        ), row=2, col=2)

    # ── token count bar ───────────────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=folios, y=tokens,
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in secs],
        showlegend=False,
        hovertemplate="%{x}: %{y} tokens<extra></extra>",
    ), row=3, col=1)

    # ── top dissimilar pairs table ────────────────────────────────────────────
    fa_d = [folios[ui[k]] for k in top_dis_idx]
    fb_d = [folios[uj[k]] for k in top_dis_idx]
    sv_d = [f"{vals[k]:.4f}" for k in top_dis_idx]
    sp_d = [f"{secs[ui[k]]}|{secs[uj[k]]}" for k in top_dis_idx]
    fig.add_trace(go.Table(
        header=dict(values=["Folio A", "Folio B", "Cosine", "Sections"],
                    fill_color="#263238", font_color="white",
                    align="left", font_size=9),
        cells=dict(values=[fa_d, fb_d, sv_d, sp_d], align="left", font_size=8),
    ), row=3, col=2)

    fig.update_layout(
        title="Pairwise folio similarity matrix — SIF embeddings + Ward clustering",
        width=1600, height=1100,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        legend=dict(orientation="v", x=1.01, font_size=9),
    )
    fig.update_xaxes(tickfont=dict(size=6), tickangle=90, row=1, col=1)
    fig.update_yaxes(tickfont=dict(size=6), row=1, col=1)
    fig.update_xaxes(title_text="cosine similarity", row=2, col=2)
    fig.update_yaxes(title_text="folio pair count",  row=2, col=2)
    fig.update_xaxes(tickfont=dict(size=6), tickangle=45, row=3, col=1)
    fig.update_yaxes(title_text="token count", row=3, col=1)
    return fig


def main():
    print("Loading data…")
    words_ordered, word_idx, emb, sents, meta = load()
    print(f"  {len(sents)} sentences  dim={emb.shape[1]}")

    p_word = unigram_probs(sents)

    print("Computing SIF folio embeddings…")
    folios, mat, secs, tokens = sif_folio_embeddings(
        sents, meta, word_idx, emb, p_word)
    print(f"  {len(folios)} folios")

    print("Removing top-1 PC…")
    mat = remove_pc(mat, n=1)

    print("Computing pairwise cosine similarity…")
    sim = cosine_sim_matrix(mat)

    # Ward hierarchical clustering for reordering
    dist = np.clip(1.0 - sim, 0, 2)
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="ward")
    d = dendrogram(Z, no_plot=True)
    order = d["leaves"]

    print("Summary statistics:")
    ui, uj = np.triu_indices(len(folios), k=1)
    vals = sim[ui, uj]
    same_mask = np.array([secs[ui[k]] == secs[uj[k]] for k in range(len(ui))])
    print(f"  All pairs: mean={vals.mean():.4f}  std={vals.std():.4f}")
    print(f"  Same-sec:  mean={vals[same_mask].mean():.4f}")
    print(f"  Cross-sec: mean={vals[~same_mask].mean():.4f}")

    top5_sim = np.argsort(-vals)[:5]
    print("\nTop-5 most similar folio pairs:")
    for k in top5_sim:
        print(f"  {folios[ui[k]]} ({secs[ui[k]]}) ↔ "
              f"{folios[uj[k]]} ({secs[uj[k]]}): {vals[k]:.4f}")

    # save matrix
    df_sim = pd.DataFrame(sim, index=folios, columns=folios)
    df_sim.to_csv(DATA / "folio_sim_matrix.csv")
    print(f"\nSaved → {DATA / 'folio_sim_matrix.csv'}")

    print("Building figure…")
    fig = build_figure(folios, sim, secs, tokens, order)
    out = "folio_similarity_matrix.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
