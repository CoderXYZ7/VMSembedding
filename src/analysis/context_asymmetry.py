"""
Left-right context asymmetry for the Voynich Manuscript.

For each word w, computes:
  H_left(w)  = Shannon entropy of the distribution of words that immediately
               precede w in the corpus
  H_right(w) = Shannon entropy of the distribution of words that immediately
               follow w

Asymmetry score A(w) = H_left(w) - H_right(w)
  A >> 0  → word has many unpredictable predecessors but few successor choices
            ("closer": many things lead to it, it's a strong predictor)
  A << 0  → word has few predecessor choices but many successors
            ("opener": it can follow many things, but is hard to predict from)
  A ≈  0  → symmetric (function-word-like or equally constrained both ways)

Also computes:
  - Bidirectional predictability: H_left * H_right (words with both low)
  - Comparison with position affinity (initial vs final words)
  - UMAP scatter coloured by asymmetry score
  - Per-section mean asymmetry

Output: context_asymmetry.html   data/context_asymmetry.csv
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA     = Path("data")
MIN_FREQ = 15    # minimum word frequency to include
SECTIONS = ["Herbal", "Balneological", "Stars", "Zodiac",
            "Cosmological", "Text-only"]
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
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    emb = np.load(DATA / "embeddings_2d.npy")
    meta = pd.read_csv(DATA / "metadata.csv")
    return sents, words_ordered, emb, meta


def context_entropy(sents: list, vocab: set) -> tuple[dict, dict]:
    """Returns {word: Counter(left_context)}, {word: Counter(right_context)}."""
    left:  dict[str, Counter] = defaultdict(Counter)
    right: dict[str, Counter] = defaultdict(Counter)
    for sent in sents:
        for i, w in enumerate(sent):
            if w not in vocab:
                continue
            if i > 0 and sent[i-1] in vocab:
                left[w][sent[i-1]] += 1
            if i < len(sent)-1 and sent[i+1] in vocab:
                right[w][sent[i+1]] += 1
    return left, right


def shannon(cnt: Counter) -> float:
    total = sum(cnt.values())
    if total == 0:
        return float("nan")
    h = 0.0
    for v in cnt.values():
        p = v / total
        h -= p * math.log2(p)
    return h


def build_stats(sents: list, words_ordered: list, min_freq: int) -> pd.DataFrame:
    freq = Counter(w for sent in sents for w in sent)
    vocab = {w for w, c in freq.items() if c >= min_freq}
    left_ctx, right_ctx = context_entropy(sents, vocab)

    rows = []
    for w in vocab:
        h_l = shannon(left_ctx[w])
        h_r = shannon(right_ctx[w])
        if math.isnan(h_l) or math.isnan(h_r):
            continue
        n_left  = sum(left_ctx[w].values())
        n_right = sum(right_ctx[w].values())
        rows.append({
            "word":          w,
            "frequency":     freq[w],
            "H_left":        h_l,
            "H_right":       h_r,
            "asymmetry":     h_l - h_r,
            "H_product":     h_l * h_r,
            "n_left_ctx":    n_left,
            "n_right_ctx":   n_right,
            "n_left_types":  len(left_ctx[w]),
            "n_right_types": len(right_ctx[w]),
        })
    return pd.DataFrame(rows)


def section_asymmetry(sents: list, meta: pd.DataFrame,
                      df: pd.DataFrame) -> pd.DataFrame:
    """Per-section mean asymmetry for words in that section."""
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    sec_words: dict[str, set] = {s: set() for s in SECTIONS}
    for i, sent in enumerate(sents):
        sec = line_sec.get(i, "Unknown")
        if sec in sec_words:
            sec_words[sec].update(sent)
    word_asym = df.set_index("word")["asymmetry"].to_dict()
    rows = []
    for sec, words in sec_words.items():
        asym = [word_asym[w] for w in words if w in word_asym]
        if asym:
            rows.append({
                "section":  sec,
                "mean_A":   float(np.mean(asym)),
                "std_A":    float(np.std(asym)),
                "n_words":  len(asym),
            })
    return pd.DataFrame(rows)


def build_figure(df: pd.DataFrame, words_ordered: list,
                 emb_2d: np.ndarray, sec_df: pd.DataFrame) -> go.Figure:

    word_to_idx = {w: i for i, w in enumerate(words_ordered)}

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Asymmetry A = H_left − H_right (top ±30 words)",
            "H_left vs H_right scatter (coloured by asymmetry)",
            "UMAP coloured by context asymmetry",
            "Per-section mean asymmetry A",
            "H_left × H_right (bidirectional predictability, low=predictable)",
            "Asymmetry vs word frequency",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.10,
    )

    # ── asymmetry bar (sorted) ────────────────────────────────────────────────
    df_s = df.sort_values("asymmetry")
    top30_low  = df_s.head(30)   # most negative (openers)
    top30_high = df_s.tail(30)   # most positive (closers)
    combined = pd.concat([top30_low, top30_high])
    colors = ["#1565c0" if a < 0 else "#e53935"
              for a in combined["asymmetry"]]
    fig.add_trace(go.Bar(
        x=combined["word"], y=combined["asymmetry"],
        marker_color=colors,
        showlegend=False,
        hovertemplate="%{x}: A=%{y:.3f}<extra></extra>",
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#aaa", row=1, col=1)

    # ── H_left vs H_right scatter ─────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["H_left"], y=df["H_right"],
        mode="markers",
        text=df["word"],
        marker=dict(
            size=5, opacity=0.7,
            color=df["asymmetry"],
            colorscale="RdBu",
            cmid=0,
            colorbar=dict(x=0.47, len=0.28, title="A"),
            showscale=True,
        ),
        showlegend=False,
        hovertemplate="%{text}: H_l=%{x:.2f} H_r=%{y:.2f}<extra></extra>",
    ), row=1, col=2)
    # diagonal: A=0
    mx = max(df["H_left"].max(), df["H_right"].max())
    fig.add_trace(go.Scatter(
        x=[0, mx], y=[0, mx],
        mode="lines", line=dict(color="#aaa", dash="dot"),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=2)

    # ── UMAP coloured by asymmetry ────────────────────────────────────────────
    word_asym = df.set_index("word")["asymmetry"].to_dict()
    xs, ys, asym_v, labels = [], [], [], []
    for w, a in word_asym.items():
        idx = word_to_idx.get(w)
        if idx is not None and idx < len(emb_2d):
            xs.append(float(emb_2d[idx, 0]))
            ys.append(float(emb_2d[idx, 1]))
            asym_v.append(a)
            labels.append(w)
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers",
        text=labels,
        marker=dict(
            size=5, opacity=0.7,
            color=asym_v,
            colorscale="RdBu", cmid=0,
            colorbar=dict(x=0.97, len=0.28, title="A"),
            showscale=True,
        ),
        showlegend=False,
        hovertemplate="%{text}: A=%{marker.color:.3f}<extra></extra>",
    ), row=2, col=1)

    # ── per-section mean A bar ────────────────────────────────────────────────
    sec_s = sec_df.sort_values("mean_A", ascending=False)
    fig.add_trace(go.Bar(
        x=sec_s["section"], y=sec_s["mean_A"],
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in sec_s["section"]],
        showlegend=False,
        hovertemplate="%{x}: mean A=%{y:.3f}<extra></extra>",
        error_y=dict(type="data", array=sec_s["std_A"].tolist(),
                     visible=True),
    ), row=2, col=2)
    fig.add_hline(y=0, line_dash="dot", line_color="#aaa", row=2, col=2)

    # ── H_product (bidirectional predictability) ──────────────────────────────
    df_prod = df.sort_values("H_product")
    fig.add_trace(go.Bar(
        x=df_prod.head(30)["word"], y=df_prod.head(30)["H_product"],
        marker_color="#2e7d32",
        showlegend=False,
        hovertemplate="%{x}: H_l×H_r=%{y:.3f}<extra></extra>",
    ), row=3, col=1)

    # ── asymmetry vs frequency ────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["frequency"], y=df["asymmetry"],
        mode="markers",
        text=df["word"],
        marker=dict(size=5, color="#6a1b9a", opacity=0.5),
        showlegend=False,
        hovertemplate="%{text}: freq=%{x}  A=%{y:.3f}<extra></extra>",
    ), row=3, col=2)
    fig.add_hline(y=0, line_dash="dot", line_color="#aaa", row=3, col=2)

    fig.update_layout(
        title="Left-right context asymmetry A = H_left − H_right — Voynich words",
        width=1500, height=1100,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
    )
    fig.update_xaxes(tickangle=45, tickfont=dict(size=7), row=1, col=1)
    fig.update_yaxes(title_text="asymmetry A (bits)", row=1, col=1)
    fig.update_xaxes(title_text="H_left (bits)",    row=1, col=2)
    fig.update_yaxes(title_text="H_right (bits)",   row=1, col=2)
    fig.update_xaxes(showticklabels=False, showgrid=False, row=2, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=2, col=1)
    fig.update_yaxes(title_text="mean A (bits)",    row=2, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=7), row=3, col=1)
    fig.update_yaxes(title_text="H_l × H_r",       row=3, col=1)
    fig.update_xaxes(type="log", title_text="frequency", row=3, col=2)
    fig.update_yaxes(title_text="asymmetry A (bits)", row=3, col=2)
    return fig


def main():
    print("Loading data…")
    sents, words_ordered, emb_2d, meta = load()
    freq = Counter(w for sent in sents for w in sent)
    print(f"  {sum(freq.values()):,} tokens")

    print(f"Computing context asymmetry (min_freq={MIN_FREQ})…")
    df = build_stats(sents, words_ordered, MIN_FREQ)
    print(f"  {len(df)} words with sufficient left+right context")

    print("\nStrongest openers (A << 0, diverse successor, predictable predecessor):")
    for _, r in df.nsmallest(8, "asymmetry").iterrows():
        print(f"  {r['word']:<14} A={r['asymmetry']:+.3f}  "
              f"H_l={r['H_left']:.2f}  H_r={r['H_right']:.2f}")

    print("\nStrongest closers (A >> 0, predictable successor, diverse predecessor):")
    for _, r in df.nlargest(8, "asymmetry").iterrows():
        print(f"  {r['word']:<14} A={r['asymmetry']:+.3f}  "
              f"H_l={r['H_left']:.2f}  H_r={r['H_right']:.2f}")

    print("\nMost bidirectionally predictable (low H_l × H_r):")
    for _, r in df.nsmallest(8, "H_product").iterrows():
        print(f"  {r['word']:<14} H_l×H_r={r['H_product']:.3f}")

    sec_df = section_asymmetry(sents, meta, df)
    print("\nPer-section mean asymmetry:")
    for _, r in sec_df.sort_values("mean_A", ascending=False).iterrows():
        print(f"  {r['section']:<18}: A={r['mean_A']:+.4f}±{r['std_A']:.4f}")

    df.to_csv(DATA / "context_asymmetry.csv", index=False)
    print(f"\nSaved → {DATA / 'context_asymmetry.csv'}")

    print("Building figure…")
    fig = build_figure(df, words_ordered, emb_2d, sec_df)
    out = "context_asymmetry.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
