"""
PPMI distributional vectors for the Voynich Manuscript.

Builds a word × context-word matrix weighted by Positive PMI (PPMI),
then factorises it via truncated SVD (d=50 dimensions) to obtain dense
word vectors.  Compares these to the word2vec skip-gram embeddings:
  - Pearson correlation between pairwise cosine distances (PPMI vs w2v)
  - UMAP projections of both embedding spaces coloured by section
  - Nearest-neighbour Jaccard overlap (do both methods agree on neighbours?)
  - Section centroid distances in PPMI vs w2v space
  - Words that agree / disagree most between the two representations

PPMI is the classical NLP baseline (Bullinaria & Levy 2007) and provides
an interpretable frequency-based alternative to the neural approach.

Output: ppmi_vectors.html   data/ppmi_embeddings.npy
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA    = Path("data")
WINDOW  = 5     # symmetric context window
MIN_FREQ = 15   # minimum word frequency to include
DIM     = 50    # SVD dimensions
TOP_K   = 10    # neighbours for Jaccard comparison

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
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    with open(DATA / "vocab.json") as f:
        vocab_json = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab_json.items(), key=lambda x: x[1])]
    word_idx_w2v  = {w: i for i, w in enumerate(words_ordered)}
    emb_w2v = np.load(DATA / "embeddings.npy").astype(np.float32)
    meta = pd.read_csv(DATA / "metadata.csv")
    return sents, words_ordered, word_idx_w2v, emb_w2v, meta


def build_ppmi(sents: list, min_freq: int, window: int,
               ) -> tuple[np.ndarray, list[str]]:
    """Build PPMI matrix and return (ppmi_matrix, vocab_list)."""
    freq = Counter(w for sent in sents for w in sent)
    vocab = sorted(w for w, c in freq.items() if c >= min_freq)
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    N_total = sum(freq[w] for w in vocab)

    print(f"  Vocab size: {V}  tokens: {N_total:,}")

    # build co-occurrence counts (sparse)
    cooc = lil_matrix((V, V), dtype=np.float32)
    for sent in sents:
        words = [w for w in sent if w in w2i]
        for i, w in enumerate(words):
            for j in range(max(0, i-window), min(len(words), i+window+1)):
                if i != j:
                    cooc[w2i[w], w2i[words[j]]] += 1.0

    cooc = cooc.tocsr()
    total_cooc = cooc.sum()

    # P(w), P(c), P(w,c)
    p_w = np.array(cooc.sum(axis=1)).flatten() / total_cooc
    p_c = np.array(cooc.sum(axis=0)).flatten() / total_cooc

    # compute PPMI: max(0, log(P(w,c) / (P(w)*P(c))))
    cx = cooc.tocoo()
    ppmi_data = []
    rows_out, cols_out = [], []
    for r, c, v in zip(cx.row, cx.col, cx.data):
        if p_w[r] > 0 and p_c[c] > 0:
            pmi_val = math.log2(v / total_cooc / (p_w[r] * p_c[c]))
            if pmi_val > 0:
                ppmi_data.append(pmi_val)
                rows_out.append(r)
                cols_out.append(c)
    from scipy.sparse import csr_matrix as csr
    ppmi_mat = csr((ppmi_data, (rows_out, cols_out)), shape=(V, V))

    # truncated SVD
    svd = TruncatedSVD(n_components=DIM, random_state=42)
    ppmi_dense = svd.fit_transform(ppmi_mat)
    ppmi_dense = normalize(ppmi_dense, norm="l2")
    return ppmi_dense, vocab


def umap_2d(vecs: np.ndarray, name: str) -> np.ndarray:
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1,
                            random_state=42, n_jobs=1)
        coords = reducer.fit_transform(vecs)
        print(f"  UMAP done for {name}")
        return coords
    except Exception as e:
        print(f"  UMAP failed ({e}), using PCA")
        from sklearn.decomposition import PCA
        return PCA(n_components=2).fit_transform(vecs)


def nn_jaccard(A: np.ndarray, B: np.ndarray, k: int) -> np.ndarray:
    """For each row, compute Jaccard of top-k neighbours in A vs B."""
    def top_k_neighbours(mat, k):
        sim = mat @ mat.T
        np.fill_diagonal(sim, -np.inf)
        return np.argsort(-sim, axis=1)[:, :k]
    nbrs_A = top_k_neighbours(A, k)
    nbrs_B = top_k_neighbours(B, k)
    scores = []
    for i in range(len(A)):
        a_set = set(nbrs_A[i])
        b_set = set(nbrs_B[i])
        j = len(a_set & b_set) / len(a_set | b_set)
        scores.append(j)
    return np.array(scores)


def build_figure(ppmi_vecs: np.ndarray, vocab: list,
                 w2v_aligned: np.ndarray,
                 ppmi_2d: np.ndarray, w2v_2d: np.ndarray,
                 jaccard_scores: np.ndarray,
                 meta: pd.DataFrame, sents: list) -> go.Figure:

    # word → dominant section
    word_sec: dict[str, Counter] = defaultdict(Counter)
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    for i, sent in enumerate(sents):
        sec = line_sec.get(i, "Unknown")
        for w in sent:
            word_sec[w][sec] += 1
    dom_sec = {w: cnt.most_common(1)[0][0] for w, cnt in word_sec.items()}
    secs = [dom_sec.get(w, "Unknown") for w in vocab]

    # pairwise cosine correlation PPMI vs w2v (sample 300 words)
    n_sample = min(300, len(vocab))
    pp = ppmi_vecs[:n_sample]
    ww = w2v_aligned[:n_sample]
    sim_pp = pp @ pp.T
    sim_ww = ww @ ww.T
    ui, uj = np.triu_indices(n_sample, k=1)
    corr = float(np.corrcoef(sim_pp[ui, uj], sim_ww[ui, uj])[0, 1])

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            f"UMAP of PPMI vectors (section coloured, r={corr:.3f} vs w2v)",
            "UMAP of word2vec vectors (same section colouring)",
            "Neighbour Jaccard: PPMI vs w2v agreement per word",
            "Section centroid distances: PPMI vs w2v",
            "Most-agreed words (high Jaccard)",
            "Most-disagreed words (low Jaccard)",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.10,
    )

    # ── PPMI UMAP ──────────────────────────────────────────────────────────
    for sec in SECTIONS + ["Unknown"]:
        mask = [s == sec for s in secs]
        if not any(mask):
            continue
        xs = ppmi_2d[mask, 0]; ys = ppmi_2d[mask, 1]
        texts = [v for v, m in zip(vocab, mask) if m]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers",
            name=sec,
            marker=dict(color=SECTION_COLORS.get(sec, "#aaa"),
                        size=5, opacity=0.7),
            text=texts,
            hovertemplate="%{text}<extra>" + sec + "</extra>",
            legendgroup=sec,
        ), row=1, col=1)

    # ── w2v UMAP ───────────────────────────────────────────────────────────
    for sec in SECTIONS + ["Unknown"]:
        mask = [s == sec for s in secs]
        if not any(mask):
            continue
        xs = w2v_2d[mask, 0]; ys = w2v_2d[mask, 1]
        texts = [v for v, m in zip(vocab, mask) if m]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers",
            name=sec,
            marker=dict(color=SECTION_COLORS.get(sec, "#aaa"),
                        size=5, opacity=0.7),
            text=texts,
            hovertemplate="%{text}<extra>" + sec + "</extra>",
            legendgroup=sec,
            showlegend=False,
        ), row=1, col=2)

    # ── Jaccard histogram ─────────────────────────────────────────────────
    counts, edges = np.histogram(jaccard_scores, bins=30, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    fig.add_trace(go.Bar(
        x=centers, y=counts,
        marker_color="#6a1b9a",
        showlegend=False,
        hovertemplate="Jaccard=%{x:.2f}: %{y} words<extra></extra>",
    ), row=2, col=1)
    fig.add_vline(x=float(jaccard_scores.mean()),
                  line_dash="dash", line_color="#e53935", row=2, col=1)

    # ── section centroid distances ────────────────────────────────────────
    sec_centroids_pp: dict[str, np.ndarray] = {}
    sec_centroids_ww: dict[str, np.ndarray] = {}
    for sec in SECTIONS:
        mask = np.array([s == sec for s in secs])
        if mask.sum() < 2:
            continue
        sec_centroids_pp[sec] = ppmi_vecs[mask].mean(axis=0)
        sec_centroids_ww[sec] = w2v_aligned[mask].mean(axis=0)
    common_secs = sorted(set(sec_centroids_pp) & set(sec_centroids_ww))
    dist_pp, dist_ww = [], []
    pair_labels = []
    for i, si in enumerate(common_secs):
        for sj in common_secs[i+1:]:
            v1 = sec_centroids_pp[si]; v2 = sec_centroids_pp[sj]
            dist_pp.append(1 - float(np.dot(v1, v2) /
                           (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)))
            v1 = sec_centroids_ww[si]; v2 = sec_centroids_ww[sj]
            dist_ww.append(1 - float(np.dot(v1, v2) /
                           (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)))
            pair_labels.append(f"{si[:3]}↔{sj[:3]}")
    for label, dists, color in [("PPMI", dist_pp, "#1565c0"),
                                 ("w2v",  dist_ww, "#e53935")]:
        fig.add_trace(go.Bar(
            x=pair_labels, y=dists, name=label,
            marker_color=color, opacity=0.8,
            hovertemplate=f"{label} %{{x}}: %{{y:.3f}}<extra></extra>",
        ), row=2, col=2)

    # ── most agreed ────────────────────────────────────────────────────────
    order_agree = np.argsort(-jaccard_scores)
    top20_agree = order_agree[:20]
    fig.add_trace(go.Bar(
        x=[vocab[i] for i in top20_agree],
        y=[jaccard_scores[i] for i in top20_agree],
        marker_color="#2e7d32",
        showlegend=False,
        hovertemplate="%{x}: J=%{y:.3f}<extra></extra>",
    ), row=3, col=1)

    # ── most disagreed ─────────────────────────────────────────────────────
    top20_dis = order_agree[-20:][::-1]
    fig.add_trace(go.Bar(
        x=[vocab[i] for i in top20_dis],
        y=[jaccard_scores[i] for i in top20_dis],
        marker_color="#e53935",
        showlegend=False,
        hovertemplate="%{x}: J=%{y:.3f}<extra></extra>",
    ), row=3, col=2)

    fig.update_layout(
        title=f"PPMI distributional vectors vs word2vec "
              f"(dim={DIM}, window={WINDOW}) — pairwise cosine r={corr:.3f}",
        width=1600, height=1150,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="group",
        legend=dict(orientation="v", x=1.01, font_size=8),
    )
    for r, c in [(1,1),(1,2)]:
        fig.update_xaxes(showticklabels=False, showgrid=False, row=r, col=c)
        fig.update_yaxes(showticklabels=False, showgrid=False, row=r, col=c)
    fig.update_xaxes(title_text="Jaccard overlap",  row=2, col=1)
    fig.update_yaxes(title_text="word count",        row=2, col=1)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=2, col=2)
    fig.update_yaxes(title_text="cosine distance",   row=2, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=3, col=1)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=3, col=2)
    fig.update_yaxes(title_text="Jaccard",  row=3, col=1)
    fig.update_yaxes(title_text="Jaccard",  row=3, col=2)
    return fig


def main():
    print("Loading data…")
    sents, words_ordered, word_idx_w2v, emb_w2v, meta = load()

    print(f"Building PPMI matrix (window={WINDOW}, min_freq={MIN_FREQ})…")
    ppmi_vecs, vocab = build_ppmi(sents, MIN_FREQ, WINDOW)
    print(f"  PPMI vectors: {ppmi_vecs.shape}")

    # align w2v to same vocab
    w2v_aligned = np.array([
        emb_w2v[word_idx_w2v[w]] if w in word_idx_w2v else np.zeros(emb_w2v.shape[1])
        for w in vocab
    ], dtype=np.float32)
    w2v_aligned = normalize(w2v_aligned, norm="l2")

    print("Computing UMAP projections…")
    ppmi_2d = umap_2d(ppmi_vecs, "PPMI")
    w2v_2d  = umap_2d(w2v_aligned, "w2v")

    print(f"Computing neighbour Jaccard (k={TOP_K})…")
    j_scores = nn_jaccard(ppmi_vecs, w2v_aligned, TOP_K)
    print(f"  Mean Jaccard: {j_scores.mean():.4f}  "
          f"Std: {j_scores.std():.4f}")
    print("  Most agreed words:")
    for i in np.argsort(-j_scores)[:8]:
        print(f"    {vocab[i]:<14} J={j_scores[i]:.3f}")
    print("  Most disagreed words:")
    for i in np.argsort(j_scores)[:8]:
        print(f"    {vocab[i]:<14} J={j_scores[i]:.3f}")

    np.save(DATA / "ppmi_embeddings.npy", ppmi_vecs)
    print(f"\nSaved → {DATA / 'ppmi_embeddings.npy'}")

    print("Building figure…")
    fig = build_figure(ppmi_vecs, vocab, w2v_aligned,
                       ppmi_2d, w2v_2d, j_scores, meta, sents)
    out = "ppmi_vectors.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
