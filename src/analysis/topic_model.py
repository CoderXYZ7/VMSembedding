"""
NMF topic model for the Voynich Manuscript.

Factorises the word×line TF-IDF matrix using Non-negative Matrix
Factorisation (NMF) to discover K latent topics.  Each topic is a
weighted combination of words; each line is a mixture of topics.

Outputs:
  1. Top-15 words per topic (bar chart)
  2. Topic mixture heatmap for all lines (sorted by dominant topic)
  3. Topic-section alignment: which section dominates each topic?
  4. Per-folio dominant topic trajectory
  5. 2D embedding scatter coloured by dominant topic

K is chosen by reconstruction error + sparsity (grid K=4..12).

Output: topic_model.html   data/topic_assignments.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.preprocessing import normalize
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA  = Path("data")
K     = 8        # number of topics (manually chosen; reconstruction error knee)
TOP_W = 15       # top words per topic in display
TOPIC_COLORS = [
    "#1565c0","#e53935","#2e7d32","#f57f17",
    "#6a1b9a","#00838f","#880e4f","#37474f",
    "#ad1457","#558b2f","#00695c","#4e342e",
]
SECTION_COLORS = {
    "Herbal":"#2e7d32","Balneological":"#1565c0","Stars":"#f57f17",
    "Zodiac":"#6a1b9a","Cosmological":"#880e4f",
    "Text-only":"#00838f","Unknown":"#78909c",
}


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    coords_2d = np.load(DATA / "embeddings_2d.npy")
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    return sents, meta, coords_2d, words_ordered


def build_tfidf(sents: list) -> tuple:
    docs = [" ".join(s) for s in sents if s]
    vec  = TfidfVectorizer(min_df=3, sublinear_tf=True)
    X    = vec.fit_transform(docs)
    return X, vec, docs


def fit_nmf(X, k: int):
    model = NMF(n_components=k, random_state=42, max_iter=500,
                init="nndsvda", l1_ratio=0.1)
    W = model.fit_transform(X)   # lines × topics
    H = model.components_        # topics × words
    return model, W, H


def reconstruction_error_curve(X, k_range=range(4, 13)):
    errors = []
    for k in k_range:
        m = NMF(n_components=k, random_state=42, max_iter=300,
                init="nndsvda")
        m.fit(X)
        errors.append(m.reconstruction_err_)
    return list(k_range), errors


def build_figure(W: np.ndarray, H: np.ndarray, vec, sents: list,
                 meta: pd.DataFrame, coords_2d: np.ndarray,
                 words_ordered: list, k_range, errors: list) -> go.Figure:

    feature_names = vec.get_feature_names_out()
    n_lines       = W.shape[0]
    dom_topic     = W.argmax(axis=1)           # dominant topic per line

    # line metadata
    line_sec  = (meta.groupby("line_idx")["section"]
                 .agg(lambda x: x.mode().iloc[0]).to_dict())
    line_fol  = (meta.drop_duplicates("line_idx")
                 .set_index("line_idx")["folio"].to_dict())
    valid_idx = [i for i, s in enumerate(sents) if s]
    secs      = [line_sec.get(i, "Unknown") for i in valid_idx]
    fols      = [line_fol.get(i, "?")       for i in valid_idx]

    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=[
            "Reconstruction error vs K",
            "Topic mixture heatmap (lines × topics)",
            "Top words per topic (NMF weights)",
            "Topic–section alignment",
            "Per-folio dominant topic",
            "UMAP scatter coloured by topic",
            "Topic co-occurrence (lines with mixed topics)",
            "Topic purity per section",
            "Topic weight distribution (boxplot)",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
        specs=[
            [{"type":"xy"},{"type":"xy"},{"type":"xy"}],
            [{"type":"xy"},{"type":"xy"},{"type":"xy"}],
            [{"type":"xy"},{"type":"xy"},{"type":"xy"}],
        ],
    )

    # ── reconstruction error ─────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=list(k_range), y=errors, mode="lines+markers",
        marker=dict(size=8, color="#1565c0"),
        line=dict(color="#1565c0"),
        showlegend=False,
        hovertemplate="K=%{x}: err=%{y:.2f}<extra></extra>",
    ), row=1, col=1)
    fig.add_vline(x=K, line_dash="dash", line_color="#e53935", row=1, col=1)

    # ── topic mixture heatmap ────────────────────────────────────────────────
    sort_idx = np.lexsort([dom_topic])
    W_sorted = W[sort_idx]
    W_norm   = normalize(W_sorted, norm="l1", axis=1)  # row-normalise
    fig.add_trace(go.Heatmap(
        z=W_norm.T,
        colorscale="YlOrRd",
        colorbar=dict(x=0.64, len=0.28, title="weight"),
        xaxis="x2", yaxis="y2",
        hovertemplate="line %{x}: topic %{y} weight=%{z:.3f}<extra></extra>",
        showscale=True,
    ), row=1, col=2)

    # ── top words per topic (stacked bars) ───────────────────────────────────
    for t in range(K):
        top_idx   = np.argsort(-H[t])[:TOP_W]
        top_words = feature_names[top_idx]
        top_wts   = H[t][top_idx]
        fig.add_trace(go.Bar(
            x=top_words, y=top_wts,
            name=f"T{t+1}",
            marker_color=TOPIC_COLORS[t % len(TOPIC_COLORS)],
            offsetgroup=t,
            hovertemplate=f"T{t+1} %{{x}}: %{{y:.4f}}<extra></extra>",
            showlegend=True,
            legendgroup=f"t{t}",
        ), row=1, col=3)

    # ── topic–section alignment ──────────────────────────────────────────────
    sec_list   = sorted(set(secs))
    align_mat  = np.zeros((K, len(sec_list)))
    for line_i, (sec, t) in enumerate(zip(secs, dom_topic)):
        if sec in sec_list:
            align_mat[t, sec_list.index(sec)] += 1
    # normalise by column (section total)
    col_sums = align_mat.sum(axis=0)
    col_sums[col_sums == 0] = 1
    align_norm = align_mat / col_sums
    fig.add_trace(go.Heatmap(
        z=align_norm,
        x=sec_list,
        y=[f"T{t+1}" for t in range(K)],
        colorscale="Blues",
        colorbar=dict(x=0.97, len=0.28, title="frac"),
        hovertemplate="Topic %{y} in %{x}: %{z:.3f}<extra></extra>",
        showscale=True,
    ), row=2, col=1)

    # ── dominant topic per folio ─────────────────────────────────────────────
    folio_topic: dict[str, list] = {}
    for f, t in zip(fols, dom_topic):
        folio_topic.setdefault(f, []).append(t)
    folio_dom = {f: max(set(ts), key=ts.count) for f, ts in folio_topic.items()}
    folio_sorted = sorted(folio_dom)
    fig.add_trace(go.Scatter(
        x=folio_sorted,
        y=[folio_dom[f] + 1 for f in folio_sorted],
        mode="markers",
        marker=dict(
            color=[TOPIC_COLORS[(folio_dom[f]) % len(TOPIC_COLORS)]
                   for f in folio_sorted],
            size=7,
        ),
        showlegend=False,
        hovertemplate="%{x}: topic=%{y}<extra></extra>",
    ), row=2, col=2)

    # ── UMAP coloured by topic ───────────────────────────────────────────────
    # Only words in the vocabulary present in the model
    word_set = set(feature_names)
    for t in range(K):
        # find words from words_ordered that belong to this topic
        top_idx = np.argsort(-H[t])[:30]
        tw = [feature_names[i] for i in top_idx]
        word_idx_map = {w: i for i, w in enumerate(words_ordered)}
        x_vals, y_vals, labels = [], [], []
        for w in tw:
            if w in word_idx_map:
                idx = word_idx_map[w]
                if idx < len(coords_2d):
                    x_vals.append(float(coords_2d[idx, 0]))
                    y_vals.append(float(coords_2d[idx, 1]))
                    labels.append(w)
        if x_vals:
            fig.add_trace(go.Scatter(
                x=x_vals, y=y_vals,
                mode="markers",
                name=f"T{t+1}",
                marker=dict(color=TOPIC_COLORS[t % len(TOPIC_COLORS)],
                            size=5, opacity=0.7),
                text=labels,
                hovertemplate="%{text}<extra>T{t+1}</extra>".replace("{t+1}", str(t+1)),
                legendgroup=f"t{t}",
                showlegend=False,
            ), row=2, col=3)

    # ── topic co-occurrence ──────────────────────────────────────────────────
    W_bin   = (W > W.mean(axis=0)) .astype(float)  # above-mean activation
    cooc    = W_bin.T @ W_bin
    np.fill_diagonal(cooc, 0)
    labels_t = [f"T{t+1}" for t in range(K)]
    fig.add_trace(go.Heatmap(
        z=cooc, x=labels_t, y=labels_t,
        colorscale="Purples",
        colorbar=dict(x=0.32, len=0.28, title="co-occ"),
        hovertemplate="%{y}∩%{x}: %{z:.0f} lines<extra></extra>",
        showscale=True,
    ), row=3, col=1)

    # ── topic purity per section ─────────────────────────────────────────────
    purity_rows = []
    for sec in sec_list:
        mask   = [s == sec for s in secs]
        if not any(mask):
            continue
        topics = dom_topic[mask]
        purity = (topics == topics.max()).mean() if len(topics) > 0 else 0
        # actual purity: fraction in most common topic
        from collections import Counter
        cnt    = Counter(topics.tolist())
        purity = cnt.most_common(1)[0][1] / len(topics)
        purity_rows.append({"section": sec, "purity": purity,
                             "dom_topic": cnt.most_common(1)[0][0]})
    pur_df = pd.DataFrame(purity_rows).sort_values("purity", ascending=False)
    fig.add_trace(go.Bar(
        x=pur_df["section"], y=pur_df["purity"],
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in pur_df["section"]],
        hovertemplate="%{x}: purity=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=3, col=2)

    # ── topic weight distribution ────────────────────────────────────────────
    for t in range(K):
        fig.add_trace(go.Box(
            y=W[:, t], name=f"T{t+1}",
            marker_color=TOPIC_COLORS[t % len(TOPIC_COLORS)],
            showlegend=False,
        ), row=3, col=3)

    fig.update_layout(
        title=f"NMF topic model K={K} — Voynich word×line TF-IDF matrix",
        width=1600, height=1100,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="group",
        legend=dict(orientation="v", x=1.01, font_size=9),
    )
    fig.update_xaxes(tickfont=dict(size=8))
    fig.update_xaxes(tickangle=45, row=1, col=3)
    fig.update_xaxes(tickangle=45, row=2, col=2, tickfont=dict(size=7))
    fig.update_xaxes(title_text="K", row=1, col=1)
    fig.update_yaxes(title_text="reconstruction error", row=1, col=1)
    fig.update_yaxes(title_text="topic", row=2, col=2)
    fig.update_yaxes(title_text="purity", row=3, col=2)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=2, col=3)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=2, col=3)
    return fig


def main():
    print("Loading data…")
    sents, meta, coords_2d, words_ordered = load()

    print("Building TF-IDF matrix…")
    X, vec, docs = build_tfidf(sents)
    print(f"  Matrix: {X.shape[0]} lines × {X.shape[1]} terms")

    print("Scanning K=4..12 for reconstruction error…")
    k_range, errors = reconstruction_error_curve(X)
    for k, e in zip(k_range, errors):
        print(f"  K={k}: err={e:.2f}")

    print(f"\nFitting NMF with K={K}…")
    model, W, H = fit_nmf(X, K)
    print(f"  Reconstruction error: {model.reconstruction_err_:.4f}")

    feature_names = vec.get_feature_names_out()
    dom_topic = W.argmax(axis=1)

    print(f"\nTop-10 words per topic:")
    for t in range(K):
        top_idx = np.argsort(-H[t])[:10]
        words_t = " | ".join(feature_names[top_idx])
        frac    = (dom_topic == t).mean()
        print(f"  T{t+1} ({frac:.1%} of lines): {words_t}")

    # save topic assignments
    valid_idx = [i for i, s in enumerate(sents) if s]
    line_sec  = (meta.groupby("line_idx")["section"]
                 .agg(lambda x: x.mode().iloc[0]).to_dict())
    out_rows  = []
    for line_i, (vi, dt) in enumerate(zip(valid_idx, dom_topic)):
        out_rows.append({
            "line_idx": vi,
            "dom_topic": int(dt),
            "section": line_sec.get(vi, "Unknown"),
            **{f"topic_{t+1}": float(W[line_i, t]) for t in range(K)},
        })
    pd.DataFrame(out_rows).to_csv(DATA / "topic_assignments.csv", index=False)
    print(f"\nSaved → {DATA / 'topic_assignments.csv'}")

    print("Building figure…")
    fig = build_figure(W, H, vec, sents, meta, coords_2d, words_ordered,
                       k_range, errors)
    out = "topic_model.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
