"""
SIF (Smooth Inverse Frequency) line embeddings for the Voynich Manuscript.

Arora et al. 2017: weight each word vector by  a / (a + p(w))  where
p(w) is the unigram probability of word w and a is a smoothing constant.
After averaging, remove the first principal component to eliminate common
discourse variance.  The resulting line vectors are higher quality than
plain mean-pool for similarity and clustering tasks.

Analyses (5-panel HTML):
  1. UMAP 2D of SIF line vectors coloured by section
  2. Nearest-neighbour pairs table (most similar line pairs by SIF cosine)
  3. SIF vs mean-pool cosine similarity distribution comparison
  4. Per-section inter-line SIF cosine distribution (how homogeneous each section is)
  5. PCA trajectory of SIF line vectors along folio order

Output: sif_embeddings.html   data/sif_line_embeddings.npy
                               data/sif_line_meta.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from sklearn.decomposition import TruncatedSVD
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA  = Path("data")
A     = 1e-3     # SIF smoothing constant (Arora et al. recommend 1e-3 to 1e-4)
N_PC  = 1        # number of principal components to remove

SECTION_COLORS = {
    "Herbal":        "#2e7d32",
    "Balneological": "#1565c0",
    "Stars":         "#f57f17",
    "Zodiac":        "#6a1b9a",
    "Cosmological":  "#880e4f",
    "Text-only":     "#00838f",
    "Unknown":       "#78909c",
}


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}

    emb = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_normed = emb / norms

    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    return words_ordered, word_idx, emb, emb_normed, sents, meta


def unigram_probs(sents: list) -> dict[str, float]:
    cnt = Counter(w for sent in sents for w in sent)
    total = sum(cnt.values())
    return {w: v / total for w, v in cnt.items()}


def sif_embed(sents: list, word_idx: dict,
              emb: np.ndarray, p_word: dict[str, float],
              a: float = A) -> tuple[np.ndarray, list[int]]:
    """
    Compute SIF weighted average for each non-empty sentence.
    Returns (matrix n_lines × dim, list of valid sentence indices).
    """
    vecs = []
    valid_idx = []
    for i, sent in enumerate(sents):
        if not sent:
            continue
        weights = []
        word_vecs = []
        for w in sent:
            if w not in word_idx:
                continue
            p = p_word.get(w, 1e-9)
            weight = a / (a + p)
            word_vecs.append(emb[word_idx[w]])
            weights.append(weight)
        if not word_vecs:
            continue
        wts = np.array(weights, dtype=np.float32)
        wts /= wts.sum()
        vec = (wts[:, None] * np.array(word_vecs)).sum(axis=0)
        vecs.append(vec)
        valid_idx.append(i)
    return np.array(vecs, dtype=np.float32), valid_idx


def remove_pc(vecs: np.ndarray, n_pc: int = N_PC) -> np.ndarray:
    """Remove top-n_pc principal components from each vector."""
    svd = TruncatedSVD(n_components=n_pc, random_state=42)
    svd.fit(vecs)
    for pc_i in range(n_pc):
        pc = svd.components_[pc_i]
        vecs = vecs - (vecs @ pc[:, None]) * pc[None, :]
    return vecs


def mean_pool_embed(sents: list, word_idx: dict,
                    emb_normed: np.ndarray) -> np.ndarray:
    """Plain mean-pool for comparison."""
    vecs = []
    valid_idx = []
    for i, sent in enumerate(sents):
        if not sent:
            continue
        idxs = [word_idx[w] for w in sent if w in word_idx]
        if not idxs:
            continue
        vecs.append(emb_normed[idxs].mean(axis=0))
        valid_idx.append(i)
    return np.array(vecs, dtype=np.float32), valid_idx


def cosine_matrix(vecs: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity (upper triangle only, returns flattened)."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = vecs / norms
    # sample up to 2000 lines to keep memory tractable
    n = min(len(normed), 2000)
    sample = normed[:n]
    sim_mat = sample @ sample.T
    idx = np.triu_indices(n, k=1)
    return sim_mat[idx]


def umap_2d(vecs: np.ndarray) -> np.ndarray:
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1,
                            random_state=42, n_jobs=1)
        return reducer.fit_transform(vecs)
    except Exception:
        from sklearn.decomposition import PCA
        return PCA(n_components=2).fit_transform(vecs)


def build_figure(sif_vecs: np.ndarray, mp_vecs: np.ndarray,
                 valid_idx: list[int], sents: list,
                 meta: pd.DataFrame, coords_2d: np.ndarray) -> go.Figure:

    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    line_fol = (meta.drop_duplicates("line_idx")
                .set_index("line_idx")["folio"].to_dict())
    secs = [line_sec.get(i, "Unknown") for i in valid_idx]
    fols = [line_fol.get(i, "?")       for i in valid_idx]

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "UMAP of SIF line vectors (coloured by section)",
            "Top-20 most similar line pairs (SIF cosine)",
            "SIF vs mean-pool cosine similarity distribution",
            "Per-section inter-line SIF cosine (homogeneity)",
            "PCA trajectory of SIF line vectors (folio order)",
            "SIF cosine similarity matrix (first 200 lines)",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.10,
        specs=[
            [{"type": "xy"},      {"type": "table"}],
            [{"type": "xy"},      {"type": "xy"}],
            [{"type": "xy"},      {"type": "xy"}],
        ],
    )

    # ── UMAP scatter ─────────────────────────────────────────────────────────
    sec_list = sorted(set(secs))
    for sec in sec_list:
        mask = [s == sec for s in secs]
        x_v = coords_2d[mask, 0]
        y_v = coords_2d[mask, 1]
        idx_v = [i for i, m in zip(range(len(secs)), mask) if m]
        hover = [f"line {valid_idx[i]} ({secs[i]}) folio {fols[i]}"
                 for i in idx_v]
        fig.add_trace(go.Scatter(
            x=x_v, y=y_v, mode="markers",
            name=sec,
            marker=dict(color=SECTION_COLORS.get(sec, "#aaa"),
                        size=4, opacity=0.7),
            text=hover,
            hovertemplate="%{text}<extra></extra>",
            legendgroup=sec,
        ), row=1, col=1)

    # ── top similar pairs table ───────────────────────────────────────────────
    n_sample = min(len(sif_vecs), 800)
    norms_s = np.linalg.norm(sif_vecs[:n_sample], axis=1, keepdims=True)
    norms_s[norms_s == 0] = 1.0
    normed_s = sif_vecs[:n_sample] / norms_s
    sim_sample = normed_s @ normed_s.T
    ui, uj = np.triu_indices(n_sample, k=1)
    vals_flat = sim_sample[ui, uj]
    top_k = np.argsort(-vals_flat)[:20]
    pair_lines_a = [" ".join(sents[valid_idx[ui[t]]][:6]) + "…" for t in top_k]
    pair_lines_b = [" ".join(sents[valid_idx[uj[t]]][:6]) + "…" for t in top_k]
    pair_sims    = [f"{vals_flat[t]:.4f}" for t in top_k]
    pair_secs    = [f"{secs[ui[t]]}|{secs[uj[t]]}" for t in top_k]
    fig.add_trace(go.Table(
        header=dict(
            values=["Line A (truncated)", "Line B (truncated)", "CosSim", "Sections"],
            fill_color="#263238", font_color="white", align="left", font_size=9,
        ),
        cells=dict(
            values=[pair_lines_a, pair_lines_b, pair_sims, pair_secs],
            align="left", font_size=8,
        ),
    ), row=1, col=2)

    # ── SIF vs mean-pool cosine distribution ─────────────────────────────────
    sif_sims  = cosine_matrix(sif_vecs)
    mp_sims   = cosine_matrix(mp_vecs)
    for label, sims, color in [
        ("SIF",       sif_sims, "#1565c0"),
        ("mean-pool", mp_sims,  "#e53935"),
    ]:
        counts, edges = np.histogram(sims, bins=60, range=(-0.2, 1.0))
        centers = (edges[:-1] + edges[1:]) / 2
        fig.add_trace(go.Scatter(
            x=centers, y=counts,
            mode="lines", name=label,
            line=dict(color=color, width=2),
            fill="tozeroy", opacity=0.4,
            hovertemplate=f"{label} sim=%{{x:.2f}} count=%{{y}}<extra></extra>",
        ), row=2, col=1)

    # ── per-section inter-line cosine ─────────────────────────────────────────
    norms_all = np.linalg.norm(sif_vecs, axis=1, keepdims=True)
    norms_all[norms_all == 0] = 1.0
    normed_all = sif_vecs / norms_all
    sec_sims = {}
    for sec in sec_list:
        mask = np.array([s == sec for s in secs])
        if mask.sum() < 2:
            continue
        sub = normed_all[mask]
        n_sub = min(len(sub), 300)
        sub_s = sub[:n_sub]
        sim_sub = sub_s @ sub_s.T
        idx_t = np.triu_indices(n_sub, k=1)
        sec_sims[sec] = sim_sub[idx_t]
    sec_means = {s: float(np.mean(v)) for s, v in sec_sims.items()}
    sec_order = sorted(sec_means, key=sec_means.get, reverse=True)
    fig.add_trace(go.Bar(
        x=sec_order,
        y=[sec_means[s] for s in sec_order],
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in sec_order],
        showlegend=False,
        hovertemplate="%{x}: mean cosine=%{y:.4f}<extra></extra>",
    ), row=2, col=2)

    # ── PCA folio trajectory ─────────────────────────────────────────────────
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    pca_coords = pca.fit_transform(sif_vecs)
    folio_idx: dict[str, list] = {}
    for li, f in enumerate(fols):
        folio_idx.setdefault(f, []).append(li)
    folio_sorted = sorted(folio_idx.keys())
    xs_traj, ys_traj, sec_traj = [], [], []
    for f in folio_sorted:
        idxs = folio_idx[f]
        xs_traj.append(float(pca_coords[idxs, 0].mean()))
        ys_traj.append(float(pca_coords[idxs, 1].mean()))
        sec_traj.append(secs[idxs[0]])
    fig.add_trace(go.Scatter(
        x=xs_traj, y=ys_traj,
        mode="lines+markers",
        marker=dict(
            color=[SECTION_COLORS.get(s, "#aaa") for s in sec_traj],
            size=6,
        ),
        line=dict(color="#90a4ae", width=1),
        text=[f"{f} ({s})" for f, s in zip(folio_sorted, sec_traj)],
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ), row=3, col=1)

    # ── cosine similarity matrix (first 200) ─────────────────────────────────
    n200 = min(200, len(normed_all))
    sim200 = normed_all[:n200] @ normed_all[:n200].T
    fig.add_trace(go.Heatmap(
        z=sim200,
        colorscale="RdBu",
        zmid=0,
        colorbar=dict(x=0.97, len=0.28, title="cosine"),
        hovertemplate="line %{x} vs %{y}: %{z:.3f}<extra></extra>",
        showscale=True,
    ), row=3, col=2)

    fig.update_layout(
        title=f"SIF line embeddings (a={A}, PC removal={N_PC}) — Voynich Manuscript",
        width=1600, height=1100,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        legend=dict(orientation="v", x=1.01, font_size=9),
    )
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=1, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=1, col=1)
    fig.update_xaxes(title_text="cosine similarity", row=2, col=1)
    fig.update_yaxes(title_text="line count",        row=2, col=1)
    fig.update_xaxes(title_text="section",           row=2, col=2)
    fig.update_yaxes(title_text="mean inter-line cosine", row=2, col=2)
    fig.update_xaxes(showticklabels=False, showgrid=False, row=3, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=3, col=1)
    fig.update_xaxes(title_text="line index (0–199)",  row=3, col=2)
    fig.update_yaxes(title_text="line index (0–199)",  row=3, col=2)
    return fig


def main():
    print("Loading data…")
    words_ordered, word_idx, emb, emb_normed, sents, meta = load()
    print(f"  {len(sents)} sentences  dim={emb.shape[1]}")

    print("Computing unigram probabilities…")
    p_word = unigram_probs(sents)

    print("Computing SIF weighted line embeddings…")
    sif_raw, valid_idx = sif_embed(sents, word_idx, emb, p_word, A)
    print(f"  {len(sif_raw)} non-empty lines")

    print(f"Removing top-{N_PC} principal component(s)…")
    sif_vecs = remove_pc(sif_raw.copy(), N_PC)

    print("Computing mean-pool embeddings for comparison…")
    mp_vecs, mp_idx = mean_pool_embed(sents, word_idx, emb_normed)
    # align to same valid_idx
    mp_set = {i: j for j, i in enumerate(mp_idx)}
    mp_aligned = np.array([mp_vecs[mp_set[i]]
                            for i in valid_idx if i in mp_set], dtype=np.float32)
    # trim sif_vecs to matched length
    matched = [i for i in valid_idx if i in mp_set]
    sif_matched = sif_vecs[[j for j, i in enumerate(valid_idx) if i in mp_set]]
    print(f"  Aligned: {len(matched)} lines")

    # SIF cosine mean (vs mean-pool)
    n_s = np.linalg.norm(sif_matched, axis=1, keepdims=True)
    n_m = np.linalg.norm(mp_aligned,  axis=1, keepdims=True)
    n_s[n_s == 0] = 1.0; n_m[n_m == 0] = 1.0
    sif_n = sif_matched / n_s; mp_n = mp_aligned / n_m
    diag_sims = (sif_n * mp_n).sum(axis=1)
    print(f"  Mean SIF-vs-meanpool alignment cosine: {diag_sims.mean():.4f}")

    print("Running UMAP on SIF vectors…")
    coords_2d = umap_2d(sif_vecs)

    # save
    np.save(DATA / "sif_line_embeddings.npy", sif_vecs)
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    line_fol = (meta.drop_duplicates("line_idx")
                .set_index("line_idx")["folio"].to_dict())
    meta_rows = [{"line_idx": i,
                  "section": line_sec.get(i, "Unknown"),
                  "folio":   line_fol.get(i, "?"),
                  "n_words": len(sents[i])}
                 for i in valid_idx]
    pd.DataFrame(meta_rows).to_csv(DATA / "sif_line_meta.csv", index=False)
    print(f"Saved → {DATA / 'sif_line_embeddings.npy'}  "
          f"{DATA / 'sif_line_meta.csv'}")

    print("Building figure…")
    fig = build_figure(sif_vecs, mp_aligned, valid_idx, sents, meta, coords_2d)
    out = "sif_embeddings.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
