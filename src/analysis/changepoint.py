"""
Folio embedding change-point detection for the Voynich Manuscript.

Applies a sliding-window cosine dissimilarity test to the per-folio mean
embedding trajectory to detect abrupt shifts in semantic content.  These
shifts may correspond to:
  - Section boundaries (scribe switching topics)
  - Possible insertion of folios from a different source
  - Scribal hand changes (if different hands have different vocabulary)

Method:
  1. Load pre-computed per-folio mean embeddings (from folio_embed.py or
     recompute them here from word2vec + metadata)
  2. Compute pairwise cosine distance between adjacent folios
  3. Apply a CUSUM-style cumulative deviation detector to find change-points
  4. Also compute a kernel change-point score using a sliding window of
     width W: score(i) = mean_dist(folios[i-W:i], folios[i:i+W]) using
     maximum mean discrepancy (MMD) approximation via mean embedding
  5. Report top-K change-points and annotate with section transitions

Output: changepoint.html   data/changepoint_scores.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA   = Path("data")
WINDOW = 5    # half-width for sliding window MMD
TOP_K  = 15   # number of change-points to highlight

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
    normed = emb / norms

    meta = pd.read_csv(DATA / "metadata.csv")
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    return words_ordered, word_idx, normed, meta, sents


def compute_folio_embeddings(words_ordered: list, word_idx: dict,
                              normed: np.ndarray,
                              meta: pd.DataFrame) -> pd.DataFrame:
    """Mean-pool L2-normalised word vectors per folio."""
    folio_groups = meta.groupby("folio")
    rows = []
    for folio, grp in folio_groups:
        words_in = grp["word"].dropna().tolist()
        idxs = [word_idx[w] for w in words_in if w in word_idx]
        if not idxs:
            continue
        vec = normed[idxs].mean(axis=0)
        n = np.linalg.norm(vec)
        if n > 0:
            vec /= n
        dom_sec = grp["section"].mode().iloc[0] if len(grp) > 0 else "Unknown"
        rows.append({"folio": folio, "section": dom_sec, "vec": vec,
                     "n_tokens": len(idxs)})
    return pd.DataFrame(rows)


def adjacent_cosine_dist(vecs: np.ndarray) -> np.ndarray:
    """Cosine distance between each consecutive folio pair."""
    dists = np.zeros(len(vecs) - 1)
    for i in range(len(vecs) - 1):
        dists[i] = float(1.0 - np.dot(vecs[i], vecs[i+1]))
    return dists


def sliding_mmd(vecs: np.ndarray, w: int) -> np.ndarray:
    """
    Approximate MMD change-point score at each folio position.
    score(i) = ||mean(vecs[i-w:i]) - mean(vecs[i:i+w])||²
    Higher score = larger distributional shift at position i.
    """
    n = len(vecs)
    scores = np.full(n, np.nan)
    for i in range(w, n - w):
        left  = vecs[max(0, i-w):i].mean(axis=0)
        right = vecs[i:i+w].mean(axis=0)
        scores[i] = float(np.linalg.norm(left - right) ** 2)
    return scores


def cusum(dists: np.ndarray) -> np.ndarray:
    """CUSUM cumulative deviation from mean distance."""
    mu = np.nanmean(dists)
    cs = np.cumsum(dists - mu)
    return cs


def detect_changepoints(scores: np.ndarray, top_k: int) -> list[int]:
    """Return indices of the top-K local maxima in the MMD score."""
    valid = ~np.isnan(scores)
    valid_idx = np.where(valid)[0]
    valid_scores = scores[valid_idx]
    # simple local max: score(i) > score(i-1) and score(i) > score(i+1)
    local_max = []
    for j in range(1, len(valid_scores) - 1):
        if valid_scores[j] > valid_scores[j-1] and valid_scores[j] > valid_scores[j+1]:
            local_max.append((valid_scores[j], valid_idx[j]))
    local_max.sort(reverse=True)
    return [idx for _, idx in local_max[:top_k]]


def build_figure(folio_df: pd.DataFrame, adj_dists: np.ndarray,
                 mmd_scores: np.ndarray, cusum_vals: np.ndarray,
                 cp_indices: list) -> go.Figure:
    folios  = folio_df["folio"].tolist()
    sections = folio_df["section"].tolist()

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Adjacent folio cosine distance (section colored)",
            "Sliding-window MMD change-point score",
            "CUSUM cumulative deviation",
            "Top change-points: section context",
            "Per-section mean adjacent distance",
            "Folio token count (embedding reliability)",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
        specs=[[{"type": "xy"},    {"type": "xy"}],
               [{"type": "xy"},    {"type": "table"}],
               [{"type": "xy"},    {"type": "xy"}]],
    )

    sec_of_pair = sections[1:]  # section of folio i+1

    # ── adjacent distance ───────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=folios[1:], y=adj_dists,
        mode="markers",
        marker=dict(
            color=[SECTION_COLORS.get(s, "#aaa") for s in sec_of_pair],
            size=5, opacity=0.8,
        ),
        hovertemplate="%{x}: dist=%{y:.4f}<extra></extra>",
        showlegend=False,
    ), row=1, col=1)
    # rolling mean
    roll = pd.Series(adj_dists).rolling(5, center=True, min_periods=1).mean()
    fig.add_trace(go.Scatter(
        x=folios[1:], y=roll,
        mode="lines", line=dict(color="#263238", width=2),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=1)
    # mark change-points
    for cp in cp_indices:
        if 0 < cp < len(folios):
            fig.add_vline(x=folios[cp], line_dash="dash",
                          line_color="#e53935", line_width=1,
                          row=1, col=1)

    # ── MMD scores ──────────────────────────────────────────────────────────
    valid_mask = ~np.isnan(mmd_scores)
    fig.add_trace(go.Scatter(
        x=[f for f, v in zip(folios, valid_mask) if v],
        y=mmd_scores[valid_mask],
        mode="lines+markers",
        marker=dict(size=5, color="#1565c0"),
        line=dict(color="#1565c0"),
        showlegend=False,
        hovertemplate="%{x}: MMD=%{y:.4f}<extra></extra>",
    ), row=1, col=2)
    for cp in cp_indices:
        if 0 < cp < len(folios):
            fig.add_vline(x=folios[cp], line_dash="dash",
                          line_color="#e53935", line_width=1,
                          row=1, col=2)

    # ── CUSUM ────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=folios[1:], y=cusum_vals,
        mode="lines",
        line=dict(color="#2e7d32", width=2),
        showlegend=False,
        hovertemplate="%{x}: CUSUM=%{y:.4f}<extra></extra>",
    ), row=2, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#aaa", row=2, col=1)

    # ── change-point table ───────────────────────────────────────────────────
    cp_rows = []
    for cp in sorted(cp_indices):
        if cp < len(folios):
            before = sections[max(0, cp-1)]
            after  = sections[min(len(sections)-1, cp)]
            transition = f"{before} → {after}"
            cp_rows.append([folios[cp], f"{mmd_scores[cp]:.4f}", transition])
    if cp_rows:
        cols_t = list(zip(*cp_rows))
        fig.add_trace(go.Table(
            header=dict(values=["Folio", "MMD score", "Section transition"],
                        fill_color="#263238", font_color="white", align="left"),
            cells=dict(values=list(cols_t), align="left", font_size=11),
        ), row=2, col=2)

    # ── per-section mean adjacent distance ───────────────────────────────────
    sec_dist: dict[str, list] = {}
    for d, s in zip(adj_dists, sec_of_pair):
        sec_dist.setdefault(s, []).append(d)
    sec_means = {s: float(np.mean(v)) for s, v in sec_dist.items()}
    sec_sorted = sorted(sec_means, key=sec_means.get, reverse=True)
    fig.add_trace(go.Bar(
        x=sec_sorted,
        y=[sec_means[s] for s in sec_sorted],
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in sec_sorted],
        showlegend=False,
        hovertemplate="%{x}: mean dist=%{y:.4f}<extra></extra>",
    ), row=3, col=1)

    # ── token count reliability ───────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=folio_df["folio"], y=folio_df["n_tokens"],
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in sections],
        showlegend=False,
        hovertemplate="%{x}: %{y} tokens<extra></extra>",
    ), row=3, col=2)

    fig.update_layout(
        title=f"Folio embedding change-point detection (window={WINDOW}, top-{TOP_K} CPs)",
        width=1500, height=1000,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
    )
    fig.update_xaxes(tickfont=dict(size=7), tickangle=45)
    fig.update_yaxes(title_text="cosine distance", row=1, col=1)
    fig.update_yaxes(title_text="MMD score", row=1, col=2)
    fig.update_yaxes(title_text="CUSUM", row=2, col=1)
    fig.update_yaxes(title_text="mean dist", row=3, col=1)
    fig.update_yaxes(title_text="tokens", row=3, col=2)
    return fig


def main():
    print("Loading data…")
    words_ordered, word_idx, normed, meta, sents = load()

    print("Computing per-folio mean embeddings…")
    folio_df = compute_folio_embeddings(words_ordered, word_idx, normed, meta)
    folio_df = folio_df.sort_values("folio").reset_index(drop=True)
    print(f"  {len(folio_df)} folios")

    vecs = np.stack(folio_df["vec"].values)

    print("Computing adjacent cosine distances…")
    adj_dists = adjacent_cosine_dist(vecs)
    print(f"  Mean: {adj_dists.mean():.4f}  Max: {adj_dists.max():.4f}  "
          f"Std: {adj_dists.std():.4f}")

    print(f"Computing sliding-window MMD scores (w={WINDOW})…")
    mmd_scores = sliding_mmd(vecs, WINDOW)

    print("Computing CUSUM…")
    cusum_vals = cusum(adj_dists)

    print(f"Detecting top-{TOP_K} change-points…")
    cp_indices = detect_changepoints(mmd_scores, TOP_K)

    print(f"\nTop change-points (folio, MMD score, section transition):")
    folios   = folio_df["folio"].tolist()
    sections = folio_df["section"].tolist()
    for cp in sorted(cp_indices, key=lambda i: -mmd_scores[i]):
        before = sections[max(0, cp-1)]
        after  = sections[min(len(sections)-1, cp)]
        print(f"  {folios[cp]:<8}  MMD={mmd_scores[cp]:.4f}  "
              f"{before} → {after}")

    # save
    score_df = pd.DataFrame({
        "folio":       folio_df["folio"],
        "section":     folio_df["section"],
        "n_tokens":    folio_df["n_tokens"],
        "adj_dist":    np.concatenate([[np.nan], adj_dists]),
        "mmd_score":   mmd_scores,
        "cusum":       np.concatenate([[np.nan], cusum_vals]),
        "is_changepoint": [i in cp_indices for i in range(len(folio_df))],
    })
    score_df.to_csv(DATA / "changepoint_scores.csv", index=False)
    print(f"\nSaved → {DATA / 'changepoint_scores.csv'}")

    print("Building figure…")
    fig = build_figure(folio_df, adj_dists, mmd_scores, cusum_vals, cp_indices)
    out = "changepoint.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
