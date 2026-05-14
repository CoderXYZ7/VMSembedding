"""
Line-position word analysis for the Voynich Manuscript.

Identifies words that are significantly over-represented at specific
line positions (initial, final, second, penultimate) using:
  1. G² likelihood ratio test: is P(word | position) > P(word | corpus)?
  2. Position affinity score: P(word at pos) / P(word anywhere)
  3. Embedding comparison: do line-initial words cluster distinctly
     in the word2vec space?
  4. Section-specific position preferences
  5. Line-initial vs line-final word vocabulary overlap (how different are
     the boundary lexicons?)

Positions analysed:
  - slot-1:  first word of line
  - slot-2:  second word of line
  - slot-3:  third word of line
  - slot-last:  last word of line
  - slot-penult: penultimate word

Output: line_position_words.html   data/line_position_words.csv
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
MIN_FREQ = 8      # minimum total occurrences
G2_THRESH = 10.83  # χ²(1, p<0.001)
SECTIONS  = ["Herbal", "Balneological", "Stars", "Zodiac",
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
SLOT_COLORS = {
    "slot-1":     "#1565c0",
    "slot-2":     "#e53935",
    "slot-3":     "#2e7d32",
    "slot-last":  "#6a1b9a",
    "slot-penult":"#f57f17",
}


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}
    emb = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    return words_ordered, word_idx, emb, sents, meta


def extract_slot_words(sents: list) -> dict[str, Counter]:
    """Count words at each named slot."""
    slots: dict[str, Counter] = {
        "slot-1": Counter(), "slot-2": Counter(), "slot-3": Counter(),
        "slot-last": Counter(), "slot-penult": Counter(),
    }
    for sent in sents:
        n = len(sent)
        if n == 0:
            continue
        slots["slot-1"][sent[0]] += 1
        if n >= 2:
            slots["slot-2"][sent[1]] += 1
            slots["slot-last"][sent[-1]] += 1
        if n >= 3:
            slots["slot-3"][sent[2]] += 1
            slots["slot-penult"][sent[-2]] += 1
    return slots


def g2_test(k: int, n: int, K: int, N: int) -> float:
    """
    G² (log-likelihood ratio) for word appearing k/n times at position
    vs K/N times in full corpus.  Returns G² statistic.
    """
    if k == 0 or K == 0 or n == 0 or N == 0:
        return 0.0
    p_obs = k / n
    p_exp = K / N
    if p_obs == 0 or p_exp == 0:
        return 0.0
    def safe_log(x):
        return math.log(x) if x > 0 else 0.0
    g2 = 2 * (
        k * safe_log(p_obs / p_exp) +
        (n - k) * safe_log((1 - p_obs) / max(1 - p_exp, 1e-12))
    )
    return max(g2, 0.0)


def position_affinities(slots: dict, total_cnt: Counter,
                        N_total: int) -> dict[str, list[dict]]:
    """For each slot, return sorted list of position-affinity stats."""
    result = {}
    for slot, cnt in slots.items():
        N_slot = sum(cnt.values())
        rows = []
        for w, k in cnt.items():
            K = total_cnt[w]
            if K < MIN_FREQ:
                continue
            g2 = g2_test(k, N_slot, K, N_total)
            affinity = (k / N_slot) / (K / N_total) if K > 0 else 0.0
            rows.append({
                "word":     w,
                "slot":     slot,
                "k":        k,
                "K":        K,
                "N_slot":   N_slot,
                "N_total":  N_total,
                "g2":       g2,
                "affinity": affinity,
                "significant": g2 > G2_THRESH and affinity > 1.5,
            })
        rows.sort(key=lambda x: -x["g2"])
        result[slot] = rows
    return result


def slot_embeddings(slot_words: list[str], word_idx: dict,
                    emb: np.ndarray) -> np.ndarray | None:
    """Mean embedding of a word list."""
    idxs = [word_idx[w] for w in slot_words if w in word_idx]
    if not idxs:
        return None
    return emb[idxs].mean(axis=0)


def section_slot_counts(sents: list, meta: pd.DataFrame) -> dict[str, dict[str, Counter]]:
    """For each section: per-slot Counter."""
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    result: dict[str, dict[str, Counter]] = {
        s: {"slot-1": Counter(), "slot-last": Counter()} for s in SECTIONS
    }
    for i, sent in enumerate(sents):
        sec = line_sec.get(i, "Unknown")
        if sec not in result or len(sent) == 0:
            continue
        result[sec]["slot-1"][sent[0]] += 1
        if len(sent) >= 2:
            result[sec]["slot-last"][sent[-1]] += 1
    return result


def build_figure(affinities: dict, sents: list, meta: pd.DataFrame,
                 word_idx: dict, emb: np.ndarray,
                 coords_2d: np.ndarray, words_ordered: list) -> go.Figure:

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Top-20 slot-1 words by G² (line-initial)",
            "Top-20 slot-last words by G² (line-final)",
            "Position affinity: slot-1 vs slot-last (scatter)",
            "UMAP: line-initial (blue) vs line-final (red) words",
            "Per-section top line-initial word",
            "Vocabulary overlap: initial ∩ final / initial ∪ final",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.10,
    )

    # ── slot-1 top words ─────────────────────────────────────────────────────
    s1 = affinities["slot-1"][:20]
    fig.add_trace(go.Bar(
        x=[r["word"] for r in s1],
        y=[r["g2"]   for r in s1],
        marker_color=[SLOT_COLORS["slot-1"]] * len(s1),
        showlegend=False,
        hovertemplate="%{x}: G²=%{y:.1f}  aff=%{customdata:.2f}<extra></extra>",
        customdata=[r["affinity"] for r in s1],
    ), row=1, col=1)

    # ── slot-last top words ──────────────────────────────────────────────────
    sl = affinities["slot-last"][:20]
    fig.add_trace(go.Bar(
        x=[r["word"] for r in sl],
        y=[r["g2"]   for r in sl],
        marker_color=[SLOT_COLORS["slot-last"]] * len(sl),
        showlegend=False,
        hovertemplate="%{x}: G²=%{y:.1f}  aff=%{customdata:.2f}<extra></extra>",
        customdata=[r["affinity"] for r in sl],
    ), row=1, col=2)

    # ── affinity scatter slot-1 vs slot-last ─────────────────────────────────
    all_words = set(r["word"] for r in affinities["slot-1"]) | \
                set(r["word"] for r in affinities["slot-last"])
    aff1  = {r["word"]: r["affinity"] for r in affinities["slot-1"]}
    affl  = {r["word"]: r["affinity"] for r in affinities["slot-last"]}
    sc_x, sc_y, sc_t = [], [], []
    for w in all_words:
        a1 = aff1.get(w, 0)
        al = affl.get(w, 0)
        if a1 > 0.5 or al > 0.5:
            sc_x.append(a1); sc_y.append(al); sc_t.append(w)
    fig.add_trace(go.Scatter(
        x=sc_x, y=sc_y, mode="markers+text",
        text=sc_t, textposition="top center", textfont=dict(size=7),
        marker=dict(size=6, color="#6a1b9a", opacity=0.7),
        showlegend=False,
        hovertemplate="%{text}: aff(1)=%{x:.2f} aff(last)=%{y:.2f}<extra></extra>",
    ), row=2, col=1)
    fig.add_shape(type="line", x0=0, y0=0, x1=5, y1=5,
                  line=dict(dash="dot", color="#aaa"), row=2, col=1)

    # ── UMAP slot-1 vs slot-last ─────────────────────────────────────────────
    # get top-50 exclusive initial and final words by affinity
    init_words = [r["word"] for r in affinities["slot-1"]
                  if r["affinity"] > 2.0 and r["word"] in word_idx][:50]
    final_words = [r["word"] for r in affinities["slot-last"]
                   if r["affinity"] > 2.0 and r["word"] in word_idx][:50]
    word_idx_map = {w: i for i, w in enumerate(words_ordered)}
    for label, wlist, color, symbol in [
        ("line-initial", init_words,  "#1565c0", "circle"),
        ("line-final",   final_words, "#e53935", "diamond"),
    ]:
        xs, ys, texts = [], [], []
        for w in wlist:
            idx = word_idx_map.get(w)
            if idx is not None and idx < len(coords_2d):
                xs.append(float(coords_2d[idx, 0]))
                ys.append(float(coords_2d[idx, 1]))
                texts.append(w)
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers",
                name=label,
                marker=dict(color=color, size=7, symbol=symbol, opacity=0.8),
                text=texts,
                hovertemplate=f"%{{text}}<extra>{label}</extra>",
            ), row=2, col=2)

    # ── per-section top initial word ─────────────────────────────────────────
    sec_slots = section_slot_counts(sents, meta)
    sec_top1 = {}
    for sec, d in sec_slots.items():
        cnt = d["slot-1"]
        if cnt:
            sec_top1[sec] = cnt.most_common(1)[0]
    secs_out = [s for s in SECTIONS if s in sec_top1]
    fig.add_trace(go.Bar(
        x=secs_out,
        y=[sec_top1[s][1] for s in secs_out],
        text=[sec_top1[s][0] for s in secs_out],
        textposition="auto",
        marker_color=[SECTION_COLORS.get(s, "#aaa") for s in secs_out],
        showlegend=False,
        hovertemplate="%{x}: '%{text}' ×%{y}<extra></extra>",
    ), row=3, col=1)

    # ── vocabulary overlap bar ───────────────────────────────────────────────
    sig_init  = set(r["word"] for r in affinities["slot-1"]  if r["significant"])
    sig_final = set(r["word"] for r in affinities["slot-last"] if r["significant"])
    only_init  = len(sig_init - sig_final)
    only_final = len(sig_final - sig_init)
    both       = len(sig_init & sig_final)
    jaccard    = both / max(len(sig_init | sig_final), 1)
    fig.add_trace(go.Bar(
        x=["initial only", "final only", "shared"],
        y=[only_init, only_final, both],
        marker_color=["#1565c0", "#6a1b9a", "#e53935"],
        text=[str(v) for v in [only_init, only_final, both]],
        textposition="auto",
        showlegend=False,
        hovertemplate="%{x}: %{y} words<extra></extra>",
    ), row=3, col=2)

    fig.update_layout(
        title=f"Line-position word analysis — G² affinity (thresh p<0.001, Jaccard={jaccard:.3f})",
        width=1500, height=1050,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        legend=dict(orientation="v", x=1.01, font_size=9),
    )
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=1, col=1)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=1, col=2)
    fig.update_yaxes(title_text="G² statistic", row=1, col=1)
    fig.update_yaxes(title_text="G² statistic", row=1, col=2)
    fig.update_xaxes(title_text="affinity (slot-1)", row=2, col=1)
    fig.update_yaxes(title_text="affinity (slot-last)", row=2, col=1)
    fig.update_xaxes(showticklabels=False, row=2, col=2)
    fig.update_yaxes(showticklabels=False, row=2, col=2)
    fig.update_yaxes(title_text="occurrences", row=3, col=1)
    fig.update_yaxes(title_text="# significant words", row=3, col=2)
    return fig


def main():
    print("Loading data…")
    words_ordered, word_idx, emb, sents, meta = load()
    coords_2d = np.load(DATA / "embeddings_2d.npy")
    total_cnt = Counter(w for sent in sents for w in sent)
    N_total   = sum(total_cnt.values())
    print(f"  {N_total:,} tokens")

    print("Extracting slot-position word counts…")
    slots = extract_slot_words(sents)
    for slot, cnt in slots.items():
        print(f"  {slot}: {sum(cnt.values())} occurrences  {len(cnt)} types")

    print("Computing G² position affinities…")
    affinities = position_affinities(slots, total_cnt, N_total)

    print("\nTop line-initial words (slot-1, G²-ranked):")
    for r in affinities["slot-1"][:10]:
        print(f"  {r['word']:<14} G²={r['g2']:.1f}  "
              f"aff={r['affinity']:.2f}  freq={r['K']}")

    print("\nTop line-final words (slot-last, G²-ranked):")
    for r in affinities["slot-last"][:10]:
        print(f"  {r['word']:<14} G²={r['g2']:.1f}  "
              f"aff={r['affinity']:.2f}  freq={r['K']}")

    sig_init  = {r["word"] for r in affinities["slot-1"]  if r["significant"]}
    sig_final = {r["word"] for r in affinities["slot-last"] if r["significant"]}
    jaccard   = len(sig_init & sig_final) / max(len(sig_init | sig_final), 1)
    print(f"\n  Significant initial words: {len(sig_init)}")
    print(f"  Significant final words:   {len(sig_final)}")
    print(f"  Overlap Jaccard:           {jaccard:.3f}")

    # save
    rows = []
    for slot, rlist in affinities.items():
        rows.extend(rlist)
    pd.DataFrame(rows).to_csv(DATA / "line_position_words.csv", index=False)
    print(f"\nSaved → {DATA / 'line_position_words.csv'}")

    print("Building figure…")
    fig = build_figure(affinities, sents, meta, word_idx, emb,
                       coords_2d, words_ordered)
    out = "line_position_words.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
