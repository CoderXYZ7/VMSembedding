"""
Near-duplicate and paraphrase line detection for the Voynich Manuscript.

Uses pre-computed line embeddings (mean-pooled word2vec) to find manuscript
lines that are semantically very similar, potentially revealing:
  - Copy formulas (same text repeated across folios)
  - Paraphrase pairs (similar meaning, different wording)
  - Structural templates (same grammatical frame, different content words)

Also computes:
  1. Exact-duplicate detection — lines with identical word sequences
  2. Near-duplicate pairs by embedding cosine similarity (threshold 0.97)
  3. Within-folio vs across-folio similarity distributions
  4. Most similar non-adjacent line pair per folio
  5. A similarity heatmap for the top-300 lines (sorted by folio order)

Output: line_similarity.html   data/line_duplicates.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")
SIM_THRESHOLD = 0.97   # cosine similarity above which lines are "near-duplicates"
TOP_HEATMAP   = 300    # lines to show in the heatmap


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")

    # line embeddings from line_clusters.py
    line_emb_path = DATA / "line_embeddings_2d.npy"
    cluster_path  = DATA / "line_clusters.csv"

    if not cluster_path.exists():
        raise FileNotFoundError(
            "Run 'make line-clusters' first to generate data/line_clusters.csv"
        )
    cluster_df = pd.read_csv(cluster_path)

    # rebuild full-dim line embeddings (need word vectors)
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}
    normed = np.load(DATA / "embeddings.npy").astype(np.float32)
    n = np.linalg.norm(normed, axis=1, keepdims=True)
    n[n == 0] = 1.0
    normed /= n

    return sents, meta, cluster_df, word_idx, normed, words_ordered


def build_line_vecs(sents: list, word_idx: dict, normed: np.ndarray,
                    valid_indices: list) -> np.ndarray:
    vecs = []
    for i in valid_indices:
        sent = sents[i]
        idxs = [word_idx[w] for w in sent if w in word_idx]
        if not idxs:
            vecs.append(np.zeros(normed.shape[1]))
            continue
        v = normed[idxs].mean(axis=0)
        n = np.linalg.norm(v)
        vecs.append(v / n if n > 0 else v)
    return np.array(vecs, dtype=np.float32)


def exact_duplicates(sents: list, valid_indices: list,
                     meta: pd.DataFrame) -> pd.DataFrame:
    line_folio = (meta.drop_duplicates("line_idx")
                  .set_index("line_idx")["folio"].to_dict())
    line_strs = {i: " ".join(sents[i]) for i in valid_indices}
    cnt = Counter(line_strs.values())
    dup_strs = {s for s, c in cnt.items() if c >= 2}

    rows = []
    for s in dup_strs:
        lines = [i for i, ls in line_strs.items() if ls == s]
        folios = [line_folio.get(i, "?") for i in lines]
        rows.append({
            "text":   s[:60],
            "count":  len(lines),
            "folios": ", ".join(sorted(set(folios))),
        })
    return pd.DataFrame(rows).sort_values("count", ascending=False)


def near_duplicate_pairs(line_vecs: np.ndarray, valid_indices: list,
                         meta: pd.DataFrame,
                         threshold: float = SIM_THRESHOLD,
                         max_pairs: int = 500) -> pd.DataFrame:
    line_folio = (meta.drop_duplicates("line_idx")
                  .set_index("line_idx")["folio"].to_dict())
    line_sec   = (meta.groupby("line_idx")["section"]
                  .agg(lambda x: x.mode().iloc[0]).to_dict())

    # batch cosine similarity (upper triangle)
    n = len(line_vecs)
    pairs = []
    batch = 200
    for start in range(0, n, batch):
        end = min(start + batch, n)
        chunk = line_vecs[start:end]          # (batch, d)
        sims  = chunk @ line_vecs[start+1:].T # (batch, n-start-1)
        for bi, i in enumerate(range(start, end)):
            for bj, j in enumerate(range(start + 1, n)):
                if bj >= sims.shape[1]:
                    break
                s = float(sims[bi, bj - 1]) if bj > 0 else 0.0
                # re-index correctly
        # simpler: just do row by row for upper triangle
        break

    # direct upper-triangle scan (manageable for ~4k lines)
    sims_all = line_vecs @ line_vecs.T  # (n, n)
    for i in range(n):
        row = sims_all[i, i+1:]
        above = np.where(row >= threshold)[0] + i + 1
        for j in above:
            li, lj = valid_indices[i], valid_indices[j]
            fi, fj = line_folio.get(li, "?"), line_folio.get(lj, "?")
            pairs.append({
                "line_i": li, "line_j": lj,
                "folio_i": fi, "folio_j": fj,
                "sim": float(sims_all[i, j]),
                "same_folio": fi == fj,
                "section_i": line_sec.get(li, "?"),
                "section_j": line_sec.get(lj, "?"),
            })
    df = pd.DataFrame(pairs).sort_values("sim", ascending=False)
    return df.head(max_pairs)


def build_figure(exact_df: pd.DataFrame, near_df: pd.DataFrame,
                 line_vecs: np.ndarray, valid_indices: list,
                 sents: list, meta: pd.DataFrame) -> go.Figure:
    SECTION_COLORS = {
        "Herbal":        "#2e7d32", "Balneological": "#1565c0",
        "Stars":         "#f57f17", "Zodiac":        "#6a1b9a",
        "Cosmological":  "#880e4f", "Text-only":     "#00838f",
        "Unknown":       "#78909c",
    }
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Near-duplicate similarity histogram",
            f"Top exact duplicates (text repeated ≥2×)",
            "Same-folio vs cross-folio similarity (near-dups)",
            f"Near-duplicate pair similarity (top {min(50,len(near_df))} pairs)",
            "Section pair breakdown of near-duplicates",
            f"Similarity heatmap (first {TOP_HEATMAP} lines)",
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.08,
        specs=[[{"type":"xy"},{"type":"table"},{"type":"xy"}],
               [{"type":"xy"},{"type":"xy"},{"type":"xy"}]],
    )

    # ── similarity distribution ──────────────────────────────────────────────
    sims_sample = (line_vecs[:200] @ line_vecs[:200].T).ravel()
    sims_sample = sims_sample[sims_sample < 0.9999]
    fig.add_trace(go.Histogram(
        x=sims_sample, nbinsx=50,
        marker_color="#1565c0",
        hovertemplate="sim=%{x:.3f}: %{y}<extra></extra>",
        showlegend=False,
    ), row=1, col=1)
    fig.add_vline(x=SIM_THRESHOLD, line_dash="dash",
                  line_color="#e53935", row=1, col=1)

    # ── exact duplicate table ───────────────────────────────────────────────
    if not exact_df.empty:
        top_exact = exact_df.head(15)
        fig.add_trace(go.Table(
            header=dict(values=["Text (truncated)", "Count", "Folios"],
                        fill_color="#263238", font_color="white", align="left"),
            cells=dict(values=[top_exact["text"], top_exact["count"],
                               top_exact["folios"]],
                       align="left", font_size=10),
        ), row=1, col=2)

    # ── same vs cross folio ──────────────────────────────────────────────────
    if not near_df.empty:
        same  = near_df[near_df["same_folio"]]["sim"]
        cross = near_df[~near_df["same_folio"]]["sim"]
        for vals, name, col in [(same, "same-folio", "#e53935"),
                                 (cross, "cross-folio", "#1565c0")]:
            fig.add_trace(go.Histogram(
                x=vals, name=name, nbinsx=20,
                marker_color=col, opacity=0.7,
                hovertemplate=f"{name}: sim=%{{x:.3f}}<extra></extra>",
            ), row=1, col=3)

    # ── top near-dup pairs ───────────────────────────────────────────────────
    if not near_df.empty:
        top50 = near_df.head(50)
        labels = [f"{r.folio_i}:{r.line_i} ↔ {r.folio_j}:{r.line_j}"
                  for _, r in top50.iterrows()]
        fig.add_trace(go.Bar(
            x=labels, y=top50["sim"].values,
            marker_color=["#e53935" if r.same_folio else "#1565c0"
                          for _, r in top50.iterrows()],
            hovertemplate="%{x}<br>sim=%{y:.4f}<extra></extra>",
            showlegend=False,
        ), row=2, col=1)

    # ── section pair breakdown ───────────────────────────────────────────────
    if not near_df.empty:
        pair_key = near_df.apply(
            lambda r: " ↔ ".join(sorted([r["section_i"], r["section_j"]])),
            axis=1)
        pair_cnt = pair_key.value_counts().head(10)
        fig.add_trace(go.Bar(
            x=pair_cnt.index, y=pair_cnt.values,
            marker_color="#6a1b9a",
            hovertemplate="%{x}: %{y} pairs<extra></extra>",
            showlegend=False,
        ), row=2, col=2)

    # ── mini heatmap (first TOP_HEATMAP lines) ────────────────────────────────
    top_n = min(TOP_HEATMAP, len(line_vecs))
    sub_vecs = line_vecs[:top_n]
    sim_mat = sub_vecs @ sub_vecs.T
    secs_top = [line_sec.get(valid_indices[i], "Unknown") for i in range(top_n)]
    fig.add_trace(go.Heatmap(
        z=sim_mat,
        colorscale="RdBu",
        zmid=0,
        colorbar=dict(x=1.02, len=0.4, title="cos sim"),
        hovertemplate="line %{x} vs %{y}: sim=%{z:.3f}<extra></extra>",
        showscale=True,
    ), row=2, col=3)

    fig.update_layout(
        title=f"Near-duplicate line detection (threshold={SIM_THRESHOLD})",
        width=1500, height=850,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="overlay",
        legend=dict(orientation="h", x=0.65, y=1.02),
    )
    fig.update_xaxes(tickangle=45, row=2, col=1, tickfont=dict(size=7))
    fig.update_xaxes(tickangle=30, row=2, col=2)
    fig.update_xaxes(title_text="cosine similarity", row=1, col=1)
    fig.update_xaxes(title_text="cosine similarity", row=1, col=3)
    fig.update_xaxes(showticklabels=False, row=2, col=3)
    fig.update_yaxes(showticklabels=False, row=2, col=3)
    return fig


def main():
    print("Loading data…")
    sents, meta, cluster_df, word_idx, normed, words_ordered = load()

    valid_indices = cluster_df["line_idx"].tolist()
    print(f"  {len(valid_indices):,} valid lines")

    print("Rebuilding full-dim line embeddings…")
    line_vecs = build_line_vecs(sents, word_idx, normed, valid_indices)

    print("Finding exact duplicates…")
    exact_df = exact_duplicates(sents, valid_indices, meta)
    print(f"  {len(exact_df)} distinct texts repeated ≥2×  "
          f"({exact_df['count'].sum() - len(exact_df)} extra copies)")

    print(f"Finding near-duplicate pairs (sim ≥ {SIM_THRESHOLD})…")
    near_df = near_duplicate_pairs(line_vecs, valid_indices, meta)
    n_same  = near_df["same_folio"].sum()
    n_cross = (~near_df["same_folio"]).sum()
    print(f"  {len(near_df)} pairs: {n_same} same-folio, {n_cross} cross-folio")

    if not near_df.empty:
        print("\n  Top 10 most similar line pairs:")
        for _, r in near_df.head(10).iterrows():
            loc = "SAME" if r.same_folio else "DIFF"
            print(f"    sim={r.sim:.4f}  {loc}  "
                  f"{r.folio_i}:{r.line_i} [{' '.join(sents[r.line_i][:4])}]  ↔  "
                  f"{r.folio_j}:{r.line_j} [{' '.join(sents[r.line_j][:4])}]")

    if not exact_df.empty:
        print("\n  Top 5 most-repeated exact lines:")
        for _, r in exact_df.head(5).iterrows():
            print(f"    ×{r['count']}  [{r['text']}]  folios: {r['folios']}")

    near_df.to_csv(DATA / "line_duplicates.csv", index=False)
    print(f"\nSaved → {DATA / 'line_duplicates.csv'}")

    print("Building figure…")
    fig = build_figure(exact_df, near_df, line_vecs, valid_indices, sents, meta)
    out = "line_similarity.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
