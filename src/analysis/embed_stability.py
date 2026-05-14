"""
Word embedding stability analysis via bootstrapped retraining.

Trains N independent word2vec models (different random seeds) on the full
corpus and measures how stable each word's nearest-neighbor set is across
runs.  Stability = mean pairwise Jaccard of the top-K neighbor sets.

High stability → the embedding neighborhood reflects genuine distributional
signal.  Low stability → the word's position is noise-driven (often rare words).

Reports:
  1. Stability vs frequency scatter (confirming that stable embeddings
     correlate with frequency but the relationship is not trivial)
  2. Most stable words (trustworthy semantics) vs least stable (noisy)
  3. Stability CDF per section
  4. "Stability surprise" — words more stable than their frequency predicts
     (potential structurally important words regardless of raw count)

N=15 models, K=10 neighbors, same hyperparams as main embed.py model.

Output: embed_stability.html   data/embed_stability.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from gensim.models import Word2Vec
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")
N_MODELS = 15
K_NEIGHBORS = 10
W2V_PARAMS = dict(
    vector_size=64, window=5, min_count=3,
    sg=1, workers=4, epochs=30,
)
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
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    return sents, stats


def train_model(sents: list, seed: int) -> Word2Vec:
    return Word2Vec(sentences=sents, seed=seed, **W2V_PARAMS)


def top_k_neighbors(model: Word2Vec, word: str, k: int) -> frozenset:
    try:
        nbrs = model.wv.most_similar(word, topn=k)
        return frozenset(w for w, _ in nbrs)
    except KeyError:
        return frozenset()


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def compute_stability(sents: list, stats: pd.DataFrame) -> pd.DataFrame:
    print(f"  Training {N_MODELS} Word2Vec models…")
    models = []
    for i in range(N_MODELS):
        m = train_model(sents, seed=i * 137 + 42)
        models.append(m)
        print(f"    model {i+1}/{N_MODELS}", end="\r")
    print()

    # vocabulary is intersection of all models
    vocabs = [set(m.wv.key_to_index) for m in models]
    common_vocab = sorted(set.intersection(*vocabs))
    print(f"  Common vocabulary: {len(common_vocab):,} words")

    neighbor_sets = {w: [] for w in common_vocab}
    for m in models:
        for w in common_vocab:
            neighbor_sets[w].append(top_k_neighbors(m, w, K_NEIGHBORS))

    rows = []
    for w in common_vocab:
        nbr_list = neighbor_sets[w]
        n = len(nbr_list)
        jacs = []
        for i in range(n):
            for j in range(i + 1, n):
                jacs.append(jaccard(nbr_list[i], nbr_list[j]))
        stability = float(np.mean(jacs)) if jacs else 0.0
        freq = int(stats.loc[w, "frequency"]) if w in stats.index else 0
        sec  = stats.loc[w, "primary_section"] if w in stats.index else "Unknown"
        rows.append({"word": w, "stability": stability,
                     "frequency": freq, "section": sec})
    return pd.DataFrame(rows)


def build_figure(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Stability vs log(frequency)",
            "Stability CDF per section",
            "Stability surprise (residual above freq trend)",
            "20 most stable words (top K-NN Jaccard)",
            "20 least stable words",
            "Stability distribution by section (box)",
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.08,
    )

    df = df.copy()
    df["log_freq"] = np.log1p(df["frequency"])
    sections = sorted(df["section"].unique())

    # ── stability vs log(freq) ───────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["log_freq"], y=df["stability"],
        mode="markers",
        marker=dict(color=[SECTION_COLORS.get(s, "#aaa") for s in df["section"]],
                    size=4, opacity=0.5),
        text=df["word"],
        hovertemplate="%{text}  freq=%{x:.1f}  stab=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=1, col=1)

    # linear trend
    coeffs = np.polyfit(df["log_freq"], df["stability"], 1)
    x_line = np.linspace(df["log_freq"].min(), df["log_freq"].max(), 100)
    fig.add_trace(go.Scatter(
        x=x_line, y=np.polyval(coeffs, x_line),
        mode="lines", line=dict(color="#e53935", dash="dash"),
        showlegend=False,
    ), row=1, col=1)

    # ── CDF per section ──────────────────────────────────────────────────────
    for sec in sections:
        sub = df[df["section"] == sec]["stability"].sort_values()
        cdf = np.linspace(0, 1, len(sub))
        fig.add_trace(go.Scatter(
            x=sub, y=cdf,
            mode="lines", name=sec,
            line=dict(color=SECTION_COLORS.get(sec, "#aaa")),
            hovertemplate=f"{sec}: stab=%{{x:.3f}}<extra></extra>",
        ), row=1, col=2)

    # ── stability surprise ───────────────────────────────────────────────────
    df["predicted_stab"] = np.polyval(coeffs, df["log_freq"])
    df["surprise"] = df["stability"] - df["predicted_stab"]
    fig.add_trace(go.Scatter(
        x=df["log_freq"], y=df["surprise"],
        mode="markers",
        marker=dict(color=[SECTION_COLORS.get(s, "#aaa") for s in df["section"]],
                    size=4, opacity=0.5),
        text=df["word"],
        hovertemplate="%{text}: surprise=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=1, col=3)
    fig.add_hline(y=0, line_dash="dot", line_color="#aaa", row=1, col=3)

    # ── 20 most stable ───────────────────────────────────────────────────────
    top20 = df.nlargest(20, "stability")
    fig.add_trace(go.Bar(
        x=top20["word"], y=top20["stability"],
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in top20["section"]],
        hovertemplate="%{x}: stab=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=2, col=1)

    # ── 20 least stable ─────────────────────────────────────────────────────
    bot20 = df.nsmallest(20, "stability")
    fig.add_trace(go.Bar(
        x=bot20["word"], y=bot20["stability"],
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in bot20["section"]],
        hovertemplate="%{x}: stab=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=2, col=2)

    # ── box per section ──────────────────────────────────────────────────────
    for sec in sections:
        sub = df[df["section"] == sec]["stability"]
        fig.add_trace(go.Box(
            y=sub, name=sec,
            marker_color=SECTION_COLORS.get(sec, "#aaa"),
            showlegend=False,
        ), row=2, col=3)

    fig.update_layout(
        title=f"Word embedding stability ({N_MODELS} models, K={K_NEIGHBORS} neighbors)",
        width=1500, height=820,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        legend=dict(orientation="v", x=1.01),
    )
    fig.update_xaxes(title_text="log(freq)", row=1, col=1)
    fig.update_yaxes(title_text="mean neighbor Jaccard", row=1, col=1)
    fig.update_xaxes(title_text="stability", row=1, col=2)
    fig.update_yaxes(title_text="CDF", row=1, col=2)
    fig.update_xaxes(title_text="log(freq)", row=1, col=3)
    fig.update_yaxes(title_text="stability surprise", row=1, col=3)
    fig.update_xaxes(tickangle=45, row=2, col=1)
    fig.update_xaxes(tickangle=45, row=2, col=2)
    return fig


def main():
    print("Loading data…")
    sents, stats = load()

    print("Computing embedding stability…")
    df = compute_stability(sents, stats)

    print(f"\nOverall stability — mean: {df['stability'].mean():.3f}  "
          f"median: {df['stability'].median():.3f}")
    print("\nPer-section median stability:")
    for sec, grp in df.groupby("section"):
        print(f"  {sec:<16}  {grp['stability'].median():.3f}  (n={len(grp)})")

    print("\n10 most stable words:")
    for _, r in df.nlargest(10, "stability").iterrows():
        print(f"  {r.word:<20} stab={r.stability:.3f}  freq={r.frequency}  sec={r.section}")

    print("\n10 least stable words:")
    for _, r in df.nsmallest(10, "stability").iterrows():
        print(f"  {r.word:<20} stab={r.stability:.3f}  freq={r.frequency}  sec={r.section}")

    df.to_csv(DATA / "embed_stability.csv", index=False)
    print(f"\nSaved → {DATA / 'embed_stability.csv'}")

    print("Building figure…")
    fig = build_figure(df)
    out = "embed_stability.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
