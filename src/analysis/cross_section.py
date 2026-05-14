"""
Cross-section word borrowing and exclusivity analysis.

For each vocabulary word, computes how its token frequency distributes across
manuscript sections.  Identifies:

  1. Section-exclusive words — appear almost entirely in one section
     (chi-squared test against uniform; p < 0.001, 95%+ concentration)

  2. Cross-section "borrowed" words — used significantly in 2+ sections
     with comparable relative frequencies

  3. Section TF-IDF distinctiveness — for each section, which words are
     most over-represented relative to the whole corpus?

  4. Section vocabulary overlap matrix — how many word types do sections
     share (normalized by section size)?

  5. Embedding-based section "border words" — words whose embedding
     centroids lie equidistant between two section centroids (using the
     section distance data).

Output: cross_section.html   data/cross_section_words.csv
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import chi2_contingency
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")
SECTIONS = ["Herbal", "Balneological", "Stars", "Zodiac",
            "Cosmological", "Text-only", "Unknown"]
SECTION_COLORS = {
    "Herbal":        "#2e7d32",
    "Balneological": "#1565c0",
    "Stars":         "#f57f17",
    "Zodiac":        "#6a1b9a",
    "Cosmological":  "#880e4f",
    "Text-only":     "#00838f",
    "Unknown":       "#78909c",
}
MIN_FREQ = 10     # minimum total occurrences to include in chi-squared test
TOP_TFIDF = 12    # top TF-IDF words per section in heatmap


def load():
    meta = pd.read_csv(DATA / "metadata.csv")
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}
    normed = np.load(DATA / "embeddings.npy").astype(np.float32)
    n = np.linalg.norm(normed, axis=1, keepdims=True)
    n[n == 0] = 1.0
    normed /= n
    return meta, stats, word_idx, normed, words_ordered


def section_freq_matrix(meta: pd.DataFrame,
                        sections: list) -> pd.DataFrame:
    """Token counts per (word, section) — all sections, all words."""
    grp = (meta.groupby(["word", "section"])
           .size()
           .reset_index(name="n"))
    pivot = (grp.pivot(index="word", columns="section", values="n")
               .fillna(0)
               .astype(int))
    # ensure all sections are columns
    for s in sections:
        if s not in pivot.columns:
            pivot[s] = 0
    return pivot[sections]


def chi2_exclusivity(pivot: pd.DataFrame, min_freq: int = MIN_FREQ
                     ) -> pd.DataFrame:
    """Chi-squared test of independence for each word across sections."""
    rows = []
    section_totals = pivot.sum(axis=0)
    for word, row in pivot.iterrows():
        total = row.sum()
        if total < min_freq:
            continue
        obs = row.values
        expected = section_totals.values / section_totals.sum() * total
        # only test sections with expected ≥ 1
        mask = expected >= 1
        if mask.sum() < 2:
            continue
        chi2 = float(np.sum((obs[mask] - expected[mask]) ** 2 / expected[mask]))
        df   = int(mask.sum() - 1)
        from scipy.stats import chi2 as chi2_dist
        p = float(1 - chi2_dist.cdf(chi2, df))
        dom_sec = row.idxmax()
        dom_frac = float(row.max() / total)
        rows.append({
            "word": word, "total": int(total), "chi2": chi2, "p": p,
            "dominant_section": dom_sec, "dominant_fraction": dom_frac,
        })
    df = pd.DataFrame(rows)
    df["exclusive"] = (df["p"] < 0.001) & (df["dominant_fraction"] >= 0.85)
    df["borrowed"]  = (~df["exclusive"]) & (df["p"] >= 0.1)
    return df.sort_values("chi2", ascending=False)


def tfidf_matrix(pivot: pd.DataFrame, top_n: int = TOP_TFIDF) -> pd.DataFrame:
    """TF-IDF of words within each section."""
    sec_totals = pivot.sum(axis=0)
    tf = pivot.div(sec_totals, axis=1)  # relative freq per section

    # IDF: inverse of number of sections where word appears
    n_secs = (pivot > 0).sum(axis=1)
    idf = np.log1p(len(pivot.columns) / n_secs.clip(1))

    tfidf = tf.mul(idf, axis=0)
    # top N words per section
    rows = []
    for sec in pivot.columns:
        top = tfidf[sec].nlargest(top_n)
        for word, score in top.items():
            rows.append({"section": sec, "word": word, "tfidf": score})
    return pd.DataFrame(rows)


def overlap_matrix(pivot: pd.DataFrame) -> pd.DataFrame:
    """Normalized vocabulary overlap between all section pairs."""
    present = pivot > 0
    secs = pivot.columns.tolist()
    n = len(secs)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            a = set(present.index[present.iloc[:, i]])
            b = set(present.index[present.iloc[:, j]])
            if not a or not b:
                continue
            mat[i, j] = len(a & b) / math.sqrt(len(a) * len(b))  # cosine
    return pd.DataFrame(mat, index=secs, columns=secs)


def border_words(normed: np.ndarray, word_idx: dict, words_ordered: list,
                 stats: pd.DataFrame, top_per_pair: int = 5) -> pd.DataFrame:
    """Words whose embedding is closest to the midpoint of two section centroids."""
    secs = [s for s in SECTIONS if s in stats["primary_section"].values]
    sec_words = {s: [w for w in words_ordered
                     if w in stats.index and stats.loc[w, "primary_section"] == s]
                 for s in secs}

    def centroid(sec_name):
        idxs = [word_idx[w] for w in sec_words[sec_name] if w in word_idx]
        if not idxs:
            return np.zeros(normed.shape[1])
        c = normed[idxs].mean(axis=0)
        n = np.linalg.norm(c)
        return c / n if n > 0 else c

    centroids = {s: centroid(s) for s in secs}

    rows = []
    for i, si in enumerate(secs):
        for j, sj in enumerate(secs):
            if j <= i:
                continue
            midpoint = centroids[si] + centroids[sj]
            n = np.linalg.norm(midpoint)
            if n == 0:
                continue
            midpoint /= n
            sims = normed @ midpoint
            # exclude words whose primary section is si or sj
            candidates = [(words_ordered[k], float(sims[k]))
                          for k in np.argsort(-sims)[:200]
                          if words_ordered[k] in stats.index
                          and stats.loc[words_ordered[k], "primary_section"]
                              not in (si, sj)]
            for w, sim in candidates[:top_per_pair]:
                rows.append({"pair": f"{si} ↔ {sj}", "word": w,
                              "sim_to_midpoint": sim,
                              "section": stats.loc[w, "primary_section"]})
    return pd.DataFrame(rows)


def build_figure(chi_df: pd.DataFrame, tfidf_df: pd.DataFrame,
                 overlap_df: pd.DataFrame, border_df: pd.DataFrame,
                 sections: list) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Section vocabulary overlap (cosine)",
            f"Top {TOP_TFIDF} TF-IDF words per section",
            "Exclusive vs borrowed word distribution",
            "Most section-exclusive words (chi² ranking)",
            "Most cross-section borrowed words",
            "Section border words (midpoint embedding)",
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.08,
    )

    # ── overlap matrix heatmap ───────────────────────────────────────────────
    fig.add_trace(go.Heatmap(
        z=overlap_df.values, x=overlap_df.columns, y=overlap_df.index,
        colorscale="Blues",
        colorbar=dict(x=0.32, len=0.45, title="cosine"),
        hovertemplate="%{y} ∩ %{x} = %{z:.3f}<extra></extra>",
    ), row=1, col=1)

    # ── TF-IDF heatmap ───────────────────────────────────────────────────────
    pivot_tfidf = tfidf_df.pivot(index="word", columns="section", values="tfidf").fillna(0)
    # keep only sections in our list
    pivot_tfidf = pivot_tfidf[[s for s in sections if s in pivot_tfidf.columns]]
    # order words by max section
    pivot_tfidf = pivot_tfidf.loc[pivot_tfidf.max(axis=1).sort_values(ascending=False).index]
    fig.add_trace(go.Heatmap(
        z=pivot_tfidf.values,
        x=pivot_tfidf.columns.tolist(),
        y=pivot_tfidf.index.tolist(),
        colorscale="YlOrRd",
        colorbar=dict(x=0.67, len=0.45, title="TF-IDF"),
        hovertemplate="%{y} in %{x}: %{z:.4f}<extra></extra>",
    ), row=1, col=2)

    # ── exclusive vs borrowed counts ─────────────────────────────────────────
    excl_by_sec = (chi_df[chi_df["exclusive"]]
                   .groupby("dominant_section").size()
                   .reindex(sections, fill_value=0))
    borr_by_sec = (chi_df[chi_df["borrowed"]]
                   .groupby("dominant_section").size()
                   .reindex(sections, fill_value=0))
    fig.add_trace(go.Bar(
        x=sections, y=excl_by_sec.values, name="exclusive",
        marker_color="#1565c0",
        hovertemplate="%{x}: %{y} exclusive words<extra></extra>",
    ), row=1, col=3)
    fig.add_trace(go.Bar(
        x=sections, y=borr_by_sec.values, name="borrowed",
        marker_color="#e53935",
        hovertemplate="%{x}: %{y} borrowed words<extra></extra>",
    ), row=1, col=3)

    # ── top exclusive words ───────────────────────────────────────────────────
    excl = chi_df[chi_df["exclusive"]].nlargest(20, "chi2")
    fig.add_trace(go.Bar(
        x=excl["word"], y=excl["chi2"],
        marker_color=[SECTION_COLORS.get(s, "#aaa")
                      for s in excl["dominant_section"]],
        customdata=list(zip(excl["dominant_section"],
                            excl["dominant_fraction"],
                            excl["total"])),
        hovertemplate="%{x}<br>sec=%{customdata[0]}<br>dom%=%{customdata[1]:.0%}<br>n=%{customdata[2]}<extra></extra>",
        showlegend=False,
    ), row=2, col=1)

    # ── top borrowed words ────────────────────────────────────────────────────
    borr = chi_df[chi_df["borrowed"]].nlargest(20, "total")
    fig.add_trace(go.Bar(
        x=borr["word"], y=borr["total"],
        marker_color="#2e7d32",
        customdata=list(zip(borr["dominant_section"],
                            borr["dominant_fraction"])),
        hovertemplate="%{x}<br>dom_sec=%{customdata[0]}<br>dom%=%{customdata[1]:.0%}<br>total=%{y}<extra></extra>",
        showlegend=False,
    ), row=2, col=2)

    # ── border words ──────────────────────────────────────────────────────────
    if not border_df.empty:
        top_border = border_df.groupby("pair").first().reset_index()
        fig.add_trace(go.Bar(
            x=top_border["pair"], y=top_border["sim_to_midpoint"],
            text=top_border["word"],
            textposition="auto",
            marker_color="#6a1b9a",
            hovertemplate="%{x}<br>word=%{text}<br>sim=%{y:.3f}<extra></extra>",
            showlegend=False,
        ), row=2, col=3)

    fig.update_layout(
        title="Cross-section word borrowing and section exclusivity analysis",
        width=1500, height=850,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="stack",
        legend=dict(orientation="h", x=0.55, y=1.02),
    )
    fig.update_xaxes(tickfont=dict(size=8))
    fig.update_xaxes(tickangle=30, row=1, col=1)
    fig.update_xaxes(tickangle=30, row=1, col=2)
    fig.update_xaxes(tickangle=30, row=1, col=3)
    fig.update_xaxes(tickangle=45, row=2, col=1)
    fig.update_xaxes(tickangle=45, row=2, col=2)
    fig.update_xaxes(tickangle=45, row=2, col=3)
    fig.update_yaxes(title_text="chi²", row=2, col=1)
    fig.update_yaxes(title_text="total frequency", row=2, col=2)
    fig.update_yaxes(title_text="sim to midpoint", row=2, col=3)
    return fig


def main():
    print("Loading data…")
    meta, stats, word_idx, normed, words_ordered = load()

    sections = [s for s in SECTIONS if s in meta["section"].values]

    print("Building section×word frequency matrix…")
    pivot = section_freq_matrix(meta, sections)
    print(f"  {len(pivot):,} word types × {len(sections)} sections")

    print("Running chi-squared exclusivity test…")
    chi_df = chi2_exclusivity(pivot)
    n_excl = chi_df["exclusive"].sum()
    n_borr = chi_df["borrowed"].sum()
    print(f"  Exclusive words: {n_excl}  Borrowed words: {n_borr}")

    print("Computing TF-IDF distinctiveness…")
    tfidf_df = tfidf_matrix(pivot)

    print("Computing section vocabulary overlap…")
    overlap_df = overlap_matrix(pivot)

    print("Finding section border words…")
    border_df = border_words(normed, word_idx, words_ordered, stats)

    # save
    chi_df.to_csv(DATA / "cross_section_words.csv", index=False)
    print(f"  Saved → {DATA / 'cross_section_words.csv'}")

    print("\nTop 5 exclusive words per section:")
    for sec in sections:
        sub = chi_df[(chi_df["exclusive"]) &
                     (chi_df["dominant_section"] == sec)].head(5)
        top = ", ".join(f"{r.word}({r.total})" for _, r in sub.iterrows())
        print(f"  {sec:<16}  {top}")

    print("\nTop 10 cross-section borrowed words:")
    for _, r in chi_df[chi_df["borrowed"]].nlargest(10, "total").iterrows():
        print(f"  {r.word:<20}  total={r.total:>4}  dom={r.dominant_section} "
              f"({r.dominant_fraction:.0%})")

    print("Building figure…")
    fig = build_figure(chi_df, tfidf_df, overlap_df, border_df, sections)
    out = "cross_section.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
