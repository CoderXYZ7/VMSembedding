"""
Word sequence model for the Voynich Manuscript.

Builds a second-order Markov model over the word vocabulary and analyses:

  1. Transition entropy H(w_t | w_{t-1}) per word — how much each word
     constrains its successor (low = strong deterministic follow-up)
  2. Predictability score: the fraction of successors that are the single
     most common next word (top-1 successor probability)
  3. Bigram network: nodes=words, directed edges weighted by log(P(B|A))
     for edges above a minimum PMI threshold
  4. Top-K most "grammar-like" sequences: bigrams with highest PMI AND
     highest positional consistency (always appear in the same line slot)
  5. Per-section transition matrices: does word order differ across sections?
  6. Line-initial vs line-medial vs line-final transition entropy:
     are the constraints tightest at line boundaries?

Output: word_sequence_model.html   data/word_transitions.csv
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
MIN_FREQ = 30     # minimum word frequency to include
TOP_W    = 40     # top words to show in transition matrix
MIN_PMI  = 2.0    # minimum PMI (bits) for network edges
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
    meta = pd.read_csv(DATA / "metadata.csv")
    return sents, meta


def word_freq(sents: list) -> Counter:
    return Counter(w for sent in sents for w in sent)


def bigram_counts(sents: list) -> Counter:
    cnt: Counter = Counter()
    for sent in sents:
        for a, b in zip(sent, sent[1:]):
            cnt[(a, b)] += 1
    return cnt


def transition_entropy(bigram_cnt: Counter, vocab: set) -> dict[str, float]:
    """H(successor | word) for each word in vocab."""
    right_ctx: dict[str, Counter] = defaultdict(Counter)
    for (a, b), v in bigram_cnt.items():
        if a in vocab and b in vocab:
            right_ctx[a][b] += v
    h_dict = {}
    for w, ctx in right_ctx.items():
        total = sum(ctx.values())
        if total == 0:
            h_dict[w] = float("nan")
            continue
        h = 0.0
        for v in ctx.values():
            p = v / total
            h -= p * math.log2(p)
        h_dict[w] = h
    return h_dict


def top1_prob(bigram_cnt: Counter, vocab: set) -> dict[str, float]:
    """P(most common successor | word)."""
    right_ctx: dict[str, Counter] = defaultdict(Counter)
    for (a, b), v in bigram_cnt.items():
        if a in vocab and b in vocab:
            right_ctx[a][b] += v
    result = {}
    for w, ctx in right_ctx.items():
        total = sum(ctx.values())
        if total == 0:
            result[w] = 0.0
            continue
        result[w] = ctx.most_common(1)[0][1] / total
    return result


def pmi(bigram_cnt: Counter, unigram_cnt: Counter,
        total_tokens: int, vocab: set) -> dict[tuple, float]:
    """Pointwise mutual information for each bigram in vocab."""
    result = {}
    for (a, b), v in bigram_cnt.items():
        if a not in vocab or b not in vocab:
            continue
        p_ab = v / total_tokens
        p_a  = unigram_cnt[a] / total_tokens
        p_b  = unigram_cnt[b] / total_tokens
        if p_a == 0 or p_b == 0 or p_ab == 0:
            continue
        result[(a, b)] = math.log2(p_ab / (p_a * p_b))
    return result


def positional_consistency(sents: list, vocab: set) -> dict[tuple, float]:
    """
    For each bigram (A,B), compute the std-dev of the line slot at which A
    appears across all occurrences.  Low std = A always appears in the same
    position (grammar-like slot constraint).
    """
    slots: dict[tuple, list] = defaultdict(list)
    for sent in sents:
        n = len(sent)
        if n < 2:
            continue
        for pos, (a, b) in enumerate(zip(sent, sent[1:])):
            if a in vocab and b in vocab:
                slots[(a, b)].append(pos / max(n - 1, 1))   # normalised 0..1
    result = {}
    for pair, pos_list in slots.items():
        if len(pos_list) >= 5:
            result[pair] = float(np.std(pos_list))
    return result


def boundary_entropy(sents: list, vocab: set) -> dict[str, dict[str, float]]:
    """Transition entropy split by: line-initial, line-medial, line-final."""
    zones: dict[str, dict[str, Counter]] = {
        "initial": defaultdict(Counter),
        "medial":  defaultdict(Counter),
        "final":   defaultdict(Counter),
    }
    for sent in sents:
        n = len(sent)
        for pos, (a, b) in enumerate(zip(sent, sent[1:])):
            if a not in vocab or b not in vocab:
                continue
            if pos == 0:
                zone = "initial"
            elif pos == n - 2:
                zone = "final"
            else:
                zone = "medial"
            zones[zone][a][b] += 1
    result = {}
    for zone, ctx_map in zones.items():
        h_map = {}
        for w, ctx in ctx_map.items():
            total = sum(ctx.values())
            if total < 5:
                continue
            h = 0.0
            for v in ctx.values():
                p = v / total
                h -= p * math.log2(p)
            h_map[w] = h
        result[zone] = h_map
    return result


def section_bigrams(sents: list, meta: pd.DataFrame,
                    vocab: set) -> dict[str, Counter]:
    """Bigram counts per section."""
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    sec_cnt: dict[str, Counter] = {s: Counter() for s in SECTIONS}
    for i, sent in enumerate(sents):
        sec = line_sec.get(i, "Unknown")
        if sec not in sec_cnt:
            continue
        for a, b in zip(sent, sent[1:]):
            if a in vocab and b in vocab:
                sec_cnt[sec][(a, b)] += 1
    return sec_cnt


def build_figure(vocab_list: list, h_succ: dict, top1: dict,
                 pmi_dict: dict, pos_cons: dict,
                 boundary_h: dict, sec_bg: dict,
                 unigram_cnt: Counter) -> go.Figure:

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Successor entropy H(w_{t+1} | w_t) — top-50 words",
            "Top-1 successor probability (predictability)",
            "Boundary transition entropy: initial / medial / final",
            "Top PMI + positional-consistency bigrams (grammar candidates)",
            "Per-section top-10 bigram overlap (Jaccard)",
            "Successor entropy vs word frequency (scatter)",
        ],
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
        specs=[
            [{"type": "xy"},      {"type": "xy"}],
            [{"type": "xy"},      {"type": "table"}],
            [{"type": "xy"},      {"type": "xy"}],
        ],
    )

    # sort vocab by successor entropy
    ranked = sorted([(w, h_succ.get(w, float("nan")))
                     for w in vocab_list
                     if not math.isnan(h_succ.get(w, float("nan")))],
                    key=lambda x: x[1])
    top50 = ranked[:50]

    # ── successor entropy bar ────────────────────────────────────────────────
    words_50, h_50 = zip(*top50) if top50 else ([], [])
    fig.add_trace(go.Bar(
        x=list(words_50), y=list(h_50),
        marker_color="#1565c0",
        showlegend=False,
        hovertemplate="%{x}: H=%{y:.3f} bits<extra></extra>",
    ), row=1, col=1)

    # ── top-1 probability scatter ────────────────────────────────────────────
    words_t1 = sorted(top1, key=top1.get, reverse=True)[:50]
    fig.add_trace(go.Bar(
        x=words_t1,
        y=[top1[w] for w in words_t1],
        marker_color="#e53935",
        showlegend=False,
        hovertemplate="%{x}: P(top1)=%{y:.3f}<extra></extra>",
    ), row=1, col=2)

    # ── boundary entropy comparison ──────────────────────────────────────────
    common_words = set(boundary_h["initial"]) & set(boundary_h["medial"]) & set(boundary_h["final"])
    common_list  = sorted(common_words,
                          key=lambda w: boundary_h["medial"].get(w, 0))[:30]
    colors_bnd = {"initial": "#2e7d32", "medial": "#1565c0", "final": "#e53935"}
    for zone in ["initial", "medial", "final"]:
        fig.add_trace(go.Bar(
            x=common_list,
            y=[boundary_h[zone].get(w, 0) for w in common_list],
            name=zone,
            marker_color=colors_bnd[zone],
            opacity=0.8,
            hovertemplate=f"{zone}: %{{x}}=%{{y:.3f}}<extra></extra>",
        ), row=2, col=1)

    # ── PMI + positional consistency table ──────────────────────────────────
    # rank by PMI * (1 - pos_std) to find high-PMI, low-variance pairs
    scored = []
    for pair, pmi_v in pmi_dict.items():
        if pmi_v < MIN_PMI:
            continue
        std = pos_cons.get(pair, 1.0)
        scored.append((pair, pmi_v, std, pmi_v * (1 - min(std, 1.0))))
    scored.sort(key=lambda x: -x[3])
    top_pairs = scored[:25]
    if top_pairs:
        bg_words  = [f"{p[0]} → {p[1]}" for p, *_ in top_pairs]
        bg_pmis   = [f"{pv:.2f}"  for _, pv, *_ in top_pairs]
        bg_stds   = [f"{std:.3f}" for _, _, std, _ in top_pairs]
        bg_scores = [f"{sc:.2f}"  for *_, sc in top_pairs]
        fig.add_trace(go.Table(
            header=dict(
                values=["Bigram", "PMI (bits)", "Pos-std", "Score"],
                fill_color="#263238", font_color="white",
                align="left", font_size=9,
            ),
            cells=dict(
                values=[bg_words, bg_pmis, bg_stds, bg_scores],
                align="left", font_size=8,
            ),
        ), row=2, col=2)

    # ── per-section bigram Jaccard ───────────────────────────────────────────
    sec_names = [s for s in SECTIONS if sec_bg.get(s)]
    n_s = len(sec_names)
    jacc_mat = np.zeros((n_s, n_s))
    for i, si in enumerate(sec_names):
        set_i = set(p for p, v in sec_bg[si].items() if v >= 3)
        for j, sj in enumerate(sec_names):
            set_j = set(p for p, v in sec_bg[sj].items() if v >= 3)
            inter = len(set_i & set_j)
            union = len(set_i | set_j)
            jacc_mat[i, j] = inter / union if union > 0 else 0.0
    fig.add_trace(go.Heatmap(
        z=jacc_mat,
        x=sec_names, y=sec_names,
        colorscale="Blues",
        colorbar=dict(x=0.97, len=0.28, title="Jaccard"),
        hovertemplate="%{y}∩%{x}: %{z:.3f}<extra></extra>",
        showscale=True,
    ), row=3, col=1)

    # ── entropy vs frequency scatter ─────────────────────────────────────────
    scatter_words = [(w, h_succ[w], unigram_cnt[w])
                     for w in vocab_list
                     if w in h_succ and not math.isnan(h_succ[w])
                     and unigram_cnt[w] >= MIN_FREQ]
    if scatter_words:
        sw, sh, sf = zip(*scatter_words)
        fig.add_trace(go.Scatter(
            x=list(sf), y=list(sh),
            mode="markers",
            text=list(sw),
            marker=dict(size=5, opacity=0.6,
                        color="#6a1b9a",
                        colorscale="Viridis"),
            hovertemplate="%{text}: freq=%{x}  H=%{y:.3f}<extra></extra>",
            showlegend=False,
        ), row=3, col=2)

    fig.update_layout(
        title="Word sequence model — successor entropy, PMI, boundary constraints",
        width=1600, height=1100,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="group",
        legend=dict(orientation="v", x=1.01, font_size=9),
    )
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=1, col=1)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=1, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=2, col=1)
    fig.update_yaxes(title_text="H (bits)", row=1, col=1)
    fig.update_yaxes(title_text="P(top-1 successor)", row=1, col=2)
    fig.update_yaxes(title_text="H (bits)", row=2, col=1)
    fig.update_xaxes(title_text="frequency", row=3, col=2)
    fig.update_yaxes(title_text="successor entropy (bits)", row=3, col=2)
    return fig


def main():
    print("Loading data…")
    sents, meta = load()

    print("Computing word frequencies…")
    unigram_cnt = word_freq(sents)
    total_tokens = sum(unigram_cnt.values())
    vocab = {w for w, c in unigram_cnt.items() if c >= MIN_FREQ}
    vocab_list = sorted(vocab, key=lambda w: -unigram_cnt[w])
    print(f"  {len(vocab)} words (freq≥{MIN_FREQ}), "
          f"{total_tokens:,} tokens")

    print("Computing bigram counts…")
    bigram_cnt = bigram_counts(sents)

    print("Successor entropy H(w_{t+1}|w_t)…")
    h_succ = transition_entropy(bigram_cnt, vocab)
    ranked = sorted([(w, h) for w, h in h_succ.items()
                     if not math.isnan(h) and w in vocab],
                    key=lambda x: x[1])
    print("  Lowest successor entropy (most deterministic):")
    for w, h in ranked[:10]:
        top_next = Counter()
        for (a, b), v in bigram_cnt.items():
            if a == w and b in vocab:
                top_next[b] += v
        tn = top_next.most_common(1)
        tn_str = f"→{tn[0][0]}({tn[0][1]/sum(top_next.values()):.1%})" if tn else ""
        print(f"    {w:<12} H={h:.3f}  {tn_str}")

    print("\nTop-1 successor probability…")
    top1 = top1_prob(bigram_cnt, vocab)
    top1_ranked = sorted(top1.items(), key=lambda x: -x[1])
    for w, p in top1_ranked[:8]:
        print(f"  {w:<12} P(top1)={p:.3f}")

    print("\nComputing PMI…")
    pmi_dict = pmi(bigram_cnt, unigram_cnt, total_tokens, vocab)
    top_pmi = sorted(pmi_dict.items(), key=lambda x: -x[1])[:10]
    print("  Top PMI bigrams:")
    for (a, b), v in top_pmi:
        print(f"    {a} → {b}  PMI={v:.2f}")

    print("\nPositional consistency…")
    pos_cons = positional_consistency(sents, vocab)

    print("\nBoundary transition entropy…")
    boundary_h = boundary_entropy(sents, vocab)
    for zone, h_map in boundary_h.items():
        mean_h = np.nanmean(list(h_map.values()))
        print(f"  {zone:<8}: mean H={mean_h:.3f} bits")

    print("\nPer-section bigram counts…")
    sec_bg = section_bigrams(sents, meta, vocab)
    for sec, cnt in sec_bg.items():
        print(f"  {sec:<18}: {len(cnt)} unique bigrams")

    # save
    rows = []
    for w in vocab_list:
        rows.append({
            "word": w,
            "frequency": unigram_cnt[w],
            "successor_entropy": h_succ.get(w, float("nan")),
            "top1_prob": top1.get(w, float("nan")),
        })
    pd.DataFrame(rows).to_csv(DATA / "word_transitions.csv", index=False)
    print(f"\nSaved → {DATA / 'word_transitions.csv'}")

    print("Building figure…")
    fig = build_figure(vocab_list, h_succ, top1, pmi_dict, pos_cons,
                       boundary_h, sec_bg, unigram_cnt)
    out = "word_sequence_model.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
