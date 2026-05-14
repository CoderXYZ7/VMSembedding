"""
Bigram language model perplexity for Voynich manuscript lines.

Trains a simple bigram LM with Kneser-Ney smoothing on the full corpus,
then scores each line by its perplexity under that model.

High-perplexity lines = statistically surprising sequences (possible errors,
mixed-language passages, or highly formulaic phrases used out of context).
Low-perplexity lines = "most Voynich-typical" word sequences.

Also computes:
  - Per-section perplexity distributions
  - Perplexity trend across folio order (drift over the manuscript)
  - The 20 most and 20 least surprising lines (with their words)

Kneser-Ney smoothing parameters: discount D=0.75, backoff to unigram
continuation probability.

Output: lm_perplexity.html   data/line_perplexity.csv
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

DATA = Path("data")
BOS = "<s>"   # begin-of-sentence sentinel
EOS = "</s>"  # end-of-sentence sentinel
D = 0.75      # Kneser-Ney discount


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    return sents, meta


def kneser_ney_lm(sents: list) -> dict:
    """Build Kneser-Ney smoothed bigram LM from sentences."""
    bigram_cnt:  Counter = Counter()
    unigram_cnt: Counter = Counter()
    # KN unigram: number of distinct left contexts for each word
    left_ctx:  defaultdict = defaultdict(set)   # word → set of preceding words
    right_ctx: defaultdict = defaultdict(set)   # word → set of following words

    padded = [[BOS] + s + [EOS] for s in sents]
    for sent in padded:
        for i, w in enumerate(sent):
            unigram_cnt[w] += 1
            if i > 0:
                prev = sent[i - 1]
                bigram_cnt[(prev, w)] += 1
                left_ctx[w].add(prev)
                right_ctx[prev].add(w)

    vocab = set(unigram_cnt)
    V = len(vocab)
    total_bigrams = sum(bigram_cnt.values())

    # KN unigram continuation probability
    total_continuations = sum(len(v) for v in left_ctx.values())
    kn_unigram: dict = {}
    for w in vocab:
        kn_unigram[w] = len(left_ctx[w]) / total_continuations if total_continuations else 1 / V

    return {
        "bigram_cnt": bigram_cnt,
        "unigram_cnt": unigram_cnt,
        "kn_unigram": kn_unigram,
        "right_ctx": right_ctx,
        "V": V,
        "D": D,
    }


def kn_bigram_prob(prev: str, word: str, lm: dict) -> float:
    """P_KN(word | prev)."""
    bc = lm["bigram_cnt"].get((prev, word), 0)
    uc = lm["unigram_cnt"].get(prev, 0)
    n_right = len(lm["right_ctx"].get(prev, set()))

    if uc == 0:
        # unseen history — fall back to KN unigram
        return lm["kn_unigram"].get(word, 1e-10)

    # KN interpolation
    disc = max(bc - lm["D"], 0) / uc
    backoff_weight = (lm["D"] * n_right) / uc
    lower = lm["kn_unigram"].get(word, 1 / lm["V"])
    return disc + backoff_weight * lower


def line_perplexity(sent: list, lm: dict) -> float:
    """Per-token perplexity of a line under the KN bigram LM."""
    padded = [BOS] + sent + [EOS]
    log_prob = 0.0
    n = len(padded) - 1  # number of bigram steps
    if n == 0:
        return float("nan")
    for i in range(1, len(padded)):
        p = kn_bigram_prob(padded[i - 1], padded[i], lm)
        log_prob += math.log2(max(p, 1e-10))
    return 2 ** (-log_prob / n)


def score_all(sents: list, meta: pd.DataFrame, lm: dict) -> pd.DataFrame:
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    line_folio = (meta.drop_duplicates("line_idx")
                  .set_index("line_idx")["folio"].to_dict())

    rows = []
    for i, sent in enumerate(sents):
        if len(sent) < 2:
            continue
        ppl = line_perplexity(sent, lm)
        rows.append({
            "line_idx": i,
            "folio": line_folio.get(i, "?"),
            "section": line_sec.get(i, "Unknown"),
            "length": len(sent),
            "perplexity": ppl,
            "words": " ".join(sent[:8]),
        })
    return pd.DataFrame(rows)


def build_figure(score_df: pd.DataFrame) -> go.Figure:
    SECTION_COLORS = {
        "Herbal":        "#2e7d32",
        "Balneological": "#1565c0",
        "Stars":         "#f57f17",
        "Zodiac":        "#6a1b9a",
        "Cosmological":  "#880e4f",
        "Text-only":     "#00838f",
        "Unknown":       "#78909c",
    }

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Perplexity distribution per section (box)",
            "Perplexity vs line length",
            "Perplexity trend across folio order (rolling mean)",
            "20 lowest-perplexity lines (most Voynich-typical)",
            "20 highest-perplexity lines (most atypical)",
            "Per-section median perplexity ranking",
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.08,
    )

    sections = sorted(score_df["section"].unique())

    # ── box plot per section ────────────────────────────────────────────────
    for sec in sections:
        sub = score_df[score_df["section"] == sec]["perplexity"].dropna()
        fig.add_trace(go.Box(
            y=sub, name=sec,
            marker_color=SECTION_COLORS.get(sec, "#aaa"),
            showlegend=False,
            hovertemplate=f"{sec}: %{{y:.1f}}<extra></extra>",
        ), row=1, col=1)

    # ── perplexity vs line length ────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=score_df["length"], y=score_df["perplexity"],
        mode="markers",
        marker=dict(
            color=[SECTION_COLORS.get(s, "#aaa") for s in score_df["section"]],
            size=3, opacity=0.5,
        ),
        hovertemplate="len=%{x}  ppl=%{y:.1f}<extra></extra>",
        showlegend=False,
    ), row=1, col=2)

    # ── folio trend (rolling mean) ───────────────────────────────────────────
    window = 30
    rolling = score_df["perplexity"].rolling(window, center=True).mean()
    fig.add_trace(go.Scatter(
        x=score_df["line_idx"], y=score_df["perplexity"],
        mode="markers", marker=dict(color="#ddd", size=2),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=3)
    fig.add_trace(go.Scatter(
        x=score_df["line_idx"], y=rolling,
        mode="lines", name=f"rolling({window})",
        line=dict(color="#1565c0", width=2),
        hovertemplate="line %{x}: ppl=%{y:.1f}<extra></extra>",
        showlegend=False,
    ), row=1, col=3)

    # ── 20 lowest perplexity ────────────────────────────────────────────────
    low20 = score_df.nsmallest(20, "perplexity")
    fig.add_trace(go.Bar(
        x=low20["words"], y=low20["perplexity"],
        marker_color="#2e7d32",
        hovertemplate="%{x}<br>ppl=%{y:.1f}<extra></extra>",
        showlegend=False,
    ), row=2, col=1)

    # ── 20 highest perplexity ───────────────────────────────────────────────
    high20 = score_df.nlargest(20, "perplexity")
    fig.add_trace(go.Bar(
        x=high20["words"], y=high20["perplexity"],
        marker_color="#e53935",
        hovertemplate="%{x}<br>ppl=%{y:.1f}<extra></extra>",
        showlegend=False,
    ), row=2, col=2)

    # ── median perplexity per section ───────────────────────────────────────
    med = (score_df.groupby("section")["perplexity"]
           .median().sort_values())
    fig.add_trace(go.Bar(
        x=med.index, y=med.values,
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in med.index],
        hovertemplate="%{x}: median ppl=%{y:.1f}<extra></extra>",
        showlegend=False,
    ), row=2, col=3)

    fig.update_layout(
        title="Bigram LM perplexity (Kneser-Ney) — line-level surprise analysis",
        width=1500, height=820,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
    )
    fig.update_xaxes(tickangle=45, row=2, col=1)
    fig.update_xaxes(tickangle=45, row=2, col=2)
    fig.update_xaxes(title_text="line length (words)", row=1, col=2)
    fig.update_yaxes(title_text="perplexity", row=1, col=1)
    fig.update_yaxes(title_text="perplexity", row=1, col=2)
    fig.update_yaxes(title_text="perplexity", row=1, col=3)
    fig.update_yaxes(title_text="perplexity", row=2, col=1)
    fig.update_yaxes(title_text="perplexity", row=2, col=2)
    fig.update_yaxes(title_text="median perplexity", row=2, col=3)
    return fig


def main():
    print("Loading data…")
    sents, meta = load()

    print("Training Kneser-Ney bigram LM…")
    lm = kneser_ney_lm(sents)
    print(f"  Vocabulary: {lm['V']:,} types")

    print("Scoring all lines…")
    score_df = score_all(sents, meta, lm)
    score_df = score_df.dropna(subset=["perplexity"])
    med_ppl = score_df["perplexity"].median()
    print(f"  Median perplexity: {med_ppl:.2f}")

    print("\n  Per-section median perplexity:")
    for sec, grp in score_df.groupby("section"):
        print(f"    {sec:<16} {grp['perplexity'].median():>7.2f}  "
              f"(n={len(grp)})")

    print("\n  10 most typical lines (lowest perplexity):")
    for _, r in score_df.nsmallest(10, "perplexity").iterrows():
        print(f"    ppl={r.perplexity:>7.2f}  folio={r.folio}  [{r.words}]")

    print("\n  10 most atypical lines (highest perplexity):")
    for _, r in score_df.nlargest(10, "perplexity").iterrows():
        print(f"    ppl={r.perplexity:>7.2f}  folio={r.folio}  [{r.words}]")

    score_df.to_csv(DATA / "line_perplexity.csv", index=False)
    print(f"\n  Saved → {DATA / 'line_perplexity.csv'}")

    print("Building figure…")
    fig = build_figure(score_df)
    out = "lm_perplexity.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
