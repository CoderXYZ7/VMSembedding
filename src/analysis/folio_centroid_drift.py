"""
Folio-level semantic trajectory across the Voynich Manuscript.

For each folio, computes the mean embedding vector of all word tokens
on that folio (using the full token-level metadata, not just word types).
Reduces folio centroids to 2D with PCA, then plots the trajectory as a
connected path through semantic space — folios ordered by their numeric
index, coloured by manuscript section.

Also reports:
  - Largest semantic jumps between consecutive folios (cosine distance)
  - Section transition points
  - Most section-distinctive folios (centroid farthest from section mean)

Usage:  python3 folio_centroid_drift.py
Output: folio_drift.html
"""

import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
import plotly.graph_objects as go
import plotly.offline as offline

DATA = Path("data")

SECTION_COLORS = {
    "Herbal":        "#4caf50",
    "Balneological": "#9c27b0",
    "Zodiac":        "#ff9800",
    "Cosmological":  "#f44336",
    "Stars":         "#00bcd4",
    "Text-only":     "#795548",
    "Unknown":       "#9e9e9e",
}


def folio_sort_key(f: str) -> int:
    m = re.match(r"f(\d+)", str(f))
    return int(m.group(1)) if m else 9999


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}

    emb = np.load(DATA / "embeddings.npy").astype(np.float32)
    # L2-normalise for cosine arithmetic
    emb = normalize(emb, norm="l2")

    meta = pd.read_csv(DATA / "metadata.csv")
    return word_idx, emb, meta


def compute_folio_centroids(
    word_idx: dict, emb: np.ndarray, meta: pd.DataFrame
) -> pd.DataFrame:
    """Weighted mean embedding per folio (each token counted once)."""
    # filter to words in vocabulary
    meta_known = meta[meta["word"].isin(word_idx)].copy()
    meta_known["emb_idx"] = meta_known["word"].map(word_idx)

    rows = []
    for folio, grp in meta_known.groupby("folio"):
        indices = grp["emb_idx"].values
        centroid = emb[indices].mean(axis=0)
        # dominant section by token count
        sec_counts = grp["section"].value_counts()
        dom_sec = sec_counts.index[0]
        rows.append({
            "folio":   folio,
            "section": dom_sec,
            "n_tokens": len(grp),
            "centroid": centroid,
            "sort_key": folio_sort_key(folio),
        })
    df = pd.DataFrame(rows).sort_values("sort_key").reset_index(drop=True)
    return df


def pca_2d(centroids_list: list[np.ndarray]) -> np.ndarray:
    mat = np.stack(centroids_list, axis=0).astype(np.float32)
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(mat)


def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.dot(a, b))


def build_figure(df: pd.DataFrame, coords: np.ndarray) -> go.Figure:
    fig = go.Figure()

    df = df.copy()
    df["px"] = coords[:, 0]
    df["py"] = coords[:, 1]

    # ── trajectory line (thin grey) ──
    fig.add_trace(go.Scatter(
        x=df["px"], y=df["py"],
        mode="lines",
        line=dict(color="#d0d0d0", width=1),
        hoverinfo="skip", showlegend=False,
    ))

    # ── nodes coloured by section ──
    for sec, color in SECTION_COLORS.items():
        sub = df[df["section"] == sec]
        if sub.empty:
            continue
        hover = [
            f"<b>{row.folio}</b><br>section: {row.section}<br>tokens: {row.n_tokens}"
            for row in sub.itertuples()
        ]
        fig.add_trace(go.Scatter(
            x=sub["px"], y=sub["py"],
            mode="markers+text",
            name=sec,
            marker=dict(color=color, size=9, opacity=0.85,
                        line=dict(width=0.8, color="white")),
            text=sub["folio"],
            textfont=dict(size=7, color="rgba(30,30,30,0.50)"),
            textposition="top center",
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
        ))

    # ── arrows at every 5th step to show direction ──
    for i in range(4, len(df) - 1, 5):
        x0, y0 = df.iloc[i]["px"], df.iloc[i]["py"]
        x1, y1 = df.iloc[i + 1]["px"], df.iloc[i + 1]["py"]
        fig.add_annotation(
            ax=x0, ay=y0, x=x1, y=y1,
            xref="x", yref="y", axref="x", ayref="y",
            arrowhead=2, arrowsize=1.2, arrowwidth=1,
            arrowcolor="#aaa", showarrow=True,
        )

    fig.update_layout(
        title="Voynich folio-level semantic trajectory — PCA 2D of mean folio embeddings",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, title="PC1"),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, title="PC2"),
        plot_bgcolor="white", paper_bgcolor="white",
        width=1100, height=820,
        margin=dict(l=20, r=20, t=70, b=20),
        legend=dict(itemsizing="constant"),
    )
    return fig


def print_summary(df: pd.DataFrame):
    centroids = np.stack(df["centroid"].values)

    # consecutive cosine distances
    dists = []
    for i in range(len(df) - 1):
        d = cosine_dist(centroids[i], centroids[i + 1])
        dists.append((d, df.iloc[i]["folio"], df.iloc[i + 1]["folio"],
                      df.iloc[i]["section"], df.iloc[i + 1]["section"]))
    dists.sort(reverse=True)

    print(f"\nFolio semantic trajectory ({len(df)} folios)")
    print(f"\n  Largest semantic jumps (consecutive folios, cosine distance):")
    for d, f1, f2, s1, s2 in dists[:10]:
        same = "" if s1 == s2 else f"  [{s1} → {s2}]"
        print(f"    {f1} → {f2}   dist={d:.4f}{same}")

    # section transitions
    prev_sec = None
    print(f"\n  Section sequence (first folio of each section run):")
    for _, row in df.iterrows():
        if row["section"] != prev_sec:
            print(f"    {row['folio']:<12}  {row['section']}")
            prev_sec = row["section"]

    # section centroid spread
    print(f"\n  Within-section centroid spread (mean pairwise cosine dist):")
    for sec in SECTION_COLORS:
        sub = df[df["section"] == sec]
        if len(sub) < 2:
            continue
        c = np.stack(sub["centroid"].values)
        sim = c @ c.T
        n = len(c)
        mean_dist = float((n * n - sim.sum()) / (n * (n - 1)))
        print(f"    {sec:<18}  {len(sub):3d} folios  "
              f"mean_dist={mean_dist:.4f}")


def main():
    print("Loading data…")
    word_idx, emb, meta = load()
    print(f"  {len(word_idx)} vocabulary words, "
          f"{len(meta)} token occurrences, "
          f"{meta['folio'].nunique()} folios")

    print("Computing folio centroids…")
    df = compute_folio_centroids(word_idx, emb, meta)
    print(f"  {len(df)} folios with known-vocab tokens")

    print_summary(df)

    print("PCA 2D reduction…")
    coords = pca_2d(list(df["centroid"]))

    print("Building figure…")
    fig = build_figure(df, coords)
    out = "folio_drift.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")

    # save CSV (without numpy array column)
    df_out = df[["folio", "section", "n_tokens", "sort_key"]].copy()
    df_out["pc1"] = coords[:, 0]
    df_out["pc2"] = coords[:, 1]
    df_out.to_csv(DATA / "folio_drift.csv", index=False)
    print(f"Saved data/folio_drift.csv")


if __name__ == "__main__":
    main()
