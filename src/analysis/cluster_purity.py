"""
Cluster purity analysis for Voynich word embeddings.

Evaluates how well the embedding geometry captures known structure by
fitting KMeans to the 64-d embeddings with varying K and measuring
alignment with four ground-truth labelings:
  - Section (7 labels)
  - HMM state (6 labels)
  - EVA prefix family (8 labels)
  - Word-length bucket (short ≤4 / medium 5-6 / long ≥7)

Metrics used:
  - Adjusted Rand Index (ARI)  — measures cluster overlap with labels
  - Normalized Mutual Information (NMI)
  - V-measure (harmonic mean of homogeneity + completeness)

Also plots the full label–cluster confusion matrix as a heatmap.

Usage:  python3 cluster_purity.py
Output: cluster_purity.html
"""

import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             v_measure_score, homogeneity_score, completeness_score)
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")

PREFIX_RULES = [
    ("qo-", r"^qo"),
    ("ch-", r"^ch"),
    ("sh-", r"^sh"),
    ("d-",  r"^d[^a]"),
    ("da-", r"^da"),
    ("o-",  r"^o[^k]"),
    ("s-",  r"^s[^h]"),
    ("other", r"."),
]


def assign_prefix(word: str) -> str:
    for label, pattern in PREFIX_RULES:
        if re.match(pattern, word):
            return label
    return "other"


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    emb   = np.load(DATA / "embeddings.npy").astype(np.float32)

    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    hmm_path = DATA / "hmm_states.csv"
    hmm_map: dict = {}
    if hmm_path.exists():
        hmm_df = pd.read_csv(hmm_path)
        best = (hmm_df.sort_values("emit_prob", ascending=False)
                .drop_duplicates("word")
                .set_index("word")["hmm_state"])
        hmm_map = best.to_dict()

    return words, emb, stats, hmm_map


def build_labels(words: list, stats: pd.DataFrame, hmm_map: dict) -> pd.DataFrame:
    sec_map  = stats["primary_section"].to_dict()
    rows = []
    for w in words:
        sec  = sec_map.get(w, "Unknown")
        hmm  = hmm_map.get(w, -1)
        pfx  = assign_prefix(w)
        ln   = len(w)
        lbkt = "short(≤4)" if ln <= 4 else ("long(≥7)" if ln >= 7 else "medium(5-6)")
        rows.append({"word": w, "section": sec, "hmm": hmm,
                     "prefix": pfx, "length_bucket": lbkt})
    return pd.DataFrame(rows)


def encode_labels(series: pd.Series) -> tuple[np.ndarray, list]:
    cats = sorted(series.unique(), key=str)
    mapping = {c: i for i, c in enumerate(cats)}
    return series.map(mapping).values, cats


def evaluate(emb: np.ndarray, labels: np.ndarray, k: int,
             seed: int = 42) -> dict:
    km = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
    pred = km.fit_predict(emb)
    mask = labels >= 0  # exclude unknowns (-1)
    l, p = labels[mask], pred[mask]
    return {
        "k":   k,
        "ari": round(adjusted_rand_score(l, p), 4),
        "nmi": round(normalized_mutual_info_score(l, p, average_method="arithmetic"), 4),
        "vm":  round(v_measure_score(l, p), 4),
        "hom": round(homogeneity_score(l, p), 4),
        "com": round(completeness_score(l, p), 4),
        "pred": pred,
    }


def confusion_heatmap(labels: np.ndarray, pred: np.ndarray,
                      label_names: list, k: int) -> np.ndarray:
    n_labels = len(label_names)
    mat = np.zeros((n_labels, k), dtype=int)
    for li, pi in zip(labels, pred):
        if li >= 0:
            mat[li, pi] += 1
    # row-normalize to get row-conditional probabilities
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return mat / row_sums


def build_figure(results: dict[str, list], label_cols: dict,
                 emb: np.ndarray) -> go.Figure:
    # 2-row figure: top = metric bars per labeling, bottom = confusion heatmaps
    label_names_list = list(results.keys())
    n_labels = len(label_names_list)

    fig = make_subplots(
        rows=2, cols=n_labels,
        subplot_titles=(
            [f"{ln} — ARI/NMI/VM vs K" for ln in label_names_list] +
            [f"{ln} confusion (K=best)" for ln in label_names_list]
        ),
        vertical_spacing=0.18,
        horizontal_spacing=0.06,
    )

    colors = {"ari": "#1565c0", "nmi": "#43a047", "vm": "#e53935"}

    for col, lname in enumerate(label_names_list, start=1):
        rows_data = results[lname]
        ks = [r["k"] for r in rows_data]
        for metric, color in colors.items():
            fig.add_trace(go.Scatter(
                x=ks, y=[r[metric] for r in rows_data],
                mode="lines+markers",
                name=metric.upper() if col == 1 else None,
                showlegend=(col == 1),
                line=dict(color=color, width=1.5),
                marker=dict(size=5),
                hovertemplate=f"{metric}=%{{y:.3f}}<extra>{lname}</extra>",
            ), row=1, col=col)

        # best K = highest NMI
        best = max(rows_data, key=lambda r: r["nmi"])
        labels_enc, cats = label_cols[lname]
        mat = confusion_heatmap(labels_enc, best["pred"], cats, best["k"])
        fig.add_trace(go.Heatmap(
            z=mat,
            x=[f"C{i}" for i in range(best["k"])],
            y=cats,
            colorscale="Blues",
            showscale=False,
            hovertemplate="label=%{y}<br>cluster=%{x}<br>P=%{z:.2f}<extra></extra>",
        ), row=2, col=col)

    fig.update_layout(
        title="Voynich embedding cluster purity vs known labels",
        width=1400, height=840,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=110, b=60),
    )
    fig.update_yaxes(range=[0, 1], row=1)
    return fig


def main():
    print("Loading embeddings and labels…")
    words, emb, stats, hmm_map = load()
    label_df = build_labels(words, stats, hmm_map)

    label_columns = {
        "Section":       "section",
        "HMM state":     "hmm",
        "EVA prefix":    "prefix",
        "Word length":   "length_bucket",
    }

    k_values = [3, 4, 5, 6, 7, 8, 10, 12, 15]
    results: dict[str, list] = {}
    label_cols: dict = {}

    print(f"\nK-means purity scan (K = {k_values})…")
    print(f"{'Label':<16}  K    ARI     NMI     VM")
    for display_name, col in label_columns.items():
        enc, cats = encode_labels(label_df[col])
        label_cols[display_name] = (enc, cats)
        rows_list = []
        for k in k_values:
            r = evaluate(emb, enc, k)
            rows_list.append(r)
            print(f"  {display_name:<14}  {k:2d}  {r['ari']:.4f}  "
                  f"{r['nmi']:.4f}  {r['vm']:.4f}")
        results[display_name] = rows_list

    print("\nBest NMI per labeling:")
    for display_name, rows_list in results.items():
        best = max(rows_list, key=lambda r: r["nmi"])
        print(f"  {display_name:<16}  K={best['k']}  "
              f"ARI={best['ari']:.4f}  NMI={best['nmi']:.4f}  "
              f"VM={best['vm']:.4f}  "
              f"hom={best['hom']:.4f}  com={best['com']:.4f}")

    print("\nBuilding figure…")
    fig = build_figure(results, label_cols, emb)
    out = "cluster_purity.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
