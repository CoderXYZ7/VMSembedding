"""
Character-position entropy for the Voynich Manuscript.

For each within-word character slot (position 0, 1, 2, …, -1, -2, …) and
for each word-length bucket, this script computes:

  1. Shannon entropy of the EVA character distribution at that slot
     (lower entropy → fewer valid choices → stronger positional constraint)
  2. The dominant character and its frequency at each slot
  3. Conditional entropy H(char_k | char_{k-1}) — bigram-level constraint
     along the word (how much the previous character narrows the choice)
  4. Forward vs backward entropy asymmetry: is the word more constrained
     reading left-to-right or right-to-left?

Analyses:
  Panel 1: Heatmap of per-slot entropy by word length (rows=length, cols=slot)
  Panel 2: Dominant character per slot (first 8 lengths, overlaid)
  Panel 3: Conditional entropy H(c_k | c_{k-1}) at each within-word position
  Panel 4: Per-character mean slot-entropy profile across all positions it
           appears in (which characters are most/least positionally fixed?)
  Panel 5: Forward vs backward slot entropy curves (overall)
  Panel 6: Bigram transition probability heatmap (char × char) for slot 0→1

Output: char_position_entropy.html   data/char_position_entropy.csv
"""

import json
import math
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA    = Path("data")
MAX_LEN = 10    # maximum word length to analyse individually
MIN_OCC = 30    # minimum occurrences of a (length, slot) pair to compute entropy


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    tokens = [w for sent in sents for w in sent]
    return tokens


def slot_distributions(tokens: list) -> dict:
    """
    For each (word_length, slot) pair collect char counts.
    Also collect (slot, char) → count across all lengths.
    Returns dict keyed by (length, slot) → Counter.
    """
    dist: dict = defaultdict(Counter)
    for w in tokens:
        n = len(w)
        if n == 0 or n > MAX_LEN:
            continue
        for pos, ch in enumerate(w):
            dist[(n, pos)][ch] += 1
    return dist


def backward_slot_distributions(tokens: list) -> dict:
    """Same but slots indexed from the end: slot 0 = last char."""
    dist: dict = defaultdict(Counter)
    for w in tokens:
        n = len(w)
        if n == 0 or n > MAX_LEN:
            continue
        for rev_pos, ch in enumerate(reversed(w)):
            dist[(n, rev_pos)][ch] += 1
    return dist


def shannon(cnt: Counter) -> float:
    total = sum(cnt.values())
    if total == 0:
        return float("nan")
    h = 0.0
    for v in cnt.values():
        p = v / total
        h -= p * math.log2(p)
    return h


def conditional_slot_entropy(tokens: list, max_len: int = MAX_LEN) -> list[float]:
    """
    H(c_k | c_{k-1}) averaged over positions k=1..L-1, across all word lengths.
    Uses joint/marginal counts to compute conditional entropy properly.
    Returns list indexed by k (1-based position, i.e., k=1 is the 2nd char).
    """
    # joint[k][(prev, cur)] = count
    joint: list[Counter] = [Counter() for _ in range(max_len)]
    prev_cnt: list[Counter] = [Counter() for _ in range(max_len)]
    for w in tokens:
        n = len(w)
        if n < 2 or n > max_len:
            continue
        for k in range(1, n):
            joint[k][(w[k-1], w[k])] += 1
            prev_cnt[k][w[k-1]] += 1

    h_cond = []
    for k in range(1, max_len):
        total = sum(prev_cnt[k].values())
        if total < MIN_OCC:
            h_cond.append(float("nan"))
            continue
        # H(C_k | C_{k-1}) = sum_{prev} P(prev) * H(C_k | C_{k-1}=prev)
        hc = 0.0
        for prev, pc in prev_cnt[k].items():
            p_prev = pc / total
            # conditional distribution over cur given prev
            cur_cnt = Counter()
            for (p, c), v in joint[k].items():
                if p == prev:
                    cur_cnt[c] += v
            h_cur = shannon(cur_cnt)
            if not math.isnan(h_cur):
                hc += p_prev * h_cur
        h_cond.append(hc)
    return h_cond


def per_char_slot_entropy(tokens: list) -> dict[str, list]:
    """
    For each EVA character, collect the slot-entropy values at each position
    it appears in, weighted by frequency.  Returns {char: [mean_H_per_slot]}.
    """
    # char_slot_entropy[ch][slot] = entropy of that slot (across all lengths)
    slot_dist_all: dict[int, Counter] = defaultdict(Counter)
    for w in tokens:
        n = len(w)
        if n == 0 or n > MAX_LEN:
            continue
        for pos, ch in enumerate(w):
            slot_dist_all[pos][ch] += 1

    # Entropy at each slot (length-agnostic)
    slot_ent: dict[int, float] = {}
    for slot, cnt in slot_dist_all.items():
        slot_ent[slot] = shannon(cnt)

    # For each char: mean entropy of slots where it appears
    char_slots: dict[str, list] = defaultdict(list)
    for w in tokens:
        n = len(w)
        if n == 0 or n > MAX_LEN:
            continue
        for pos, ch in enumerate(w):
            char_slots[ch].append(slot_ent.get(pos, float("nan")))

    return {ch: vals for ch, vals in char_slots.items()}


def bigram_transition(tokens: list, slot: int = 0) -> tuple[list, np.ndarray]:
    """Bigram char→char transition probability matrix for slot→slot+1."""
    pairs: Counter = Counter()
    for w in tokens:
        if len(w) > slot + 1:
            pairs[(w[slot], w[slot+1])] += 1
    chars = sorted(set(c for pair in pairs for c in pair))
    n = len(chars)
    idx = {c: i for i, c in enumerate(chars)}
    mat = np.zeros((n, n))
    for (a, b), v in pairs.items():
        mat[idx[a], idx[b]] += v
    # row-normalise to probability
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return chars, mat / row_sums


def build_figure(tokens: list,
                 fwd_dist: dict, bwd_dist: dict,
                 cond_ent: list[float]) -> go.Figure:

    # ── build per-(length,slot) entropy matrix ───────────────────────────────
    lengths = list(range(2, MAX_LEN + 1))
    H_mat   = np.full((len(lengths), MAX_LEN), float("nan"))
    dom_char_mat = [[""] * MAX_LEN for _ in lengths]
    for li, L in enumerate(lengths):
        for slot in range(L):
            cnt = fwd_dist.get((L, slot), Counter())
            total = sum(cnt.values())
            if total >= MIN_OCC:
                H_mat[li, slot] = shannon(cnt)
                dom_char_mat[li][slot] = cnt.most_common(1)[0][0]

    # ── forward vs backward overall ─────────────────────────────────────────
    # collapse across lengths (weight by token count)
    fwd_overall = []
    bwd_overall = []
    for slot in range(MAX_LEN):
        fwd_cnt: Counter = Counter()
        bwd_cnt: Counter = Counter()
        for L in lengths:
            fwd_cnt += fwd_dist.get((L, slot), Counter())
            bwd_cnt += bwd_dist.get((L, slot), Counter())
        fwd_h = shannon(fwd_cnt) if sum(fwd_cnt.values()) >= MIN_OCC else float("nan")
        bwd_h = shannon(bwd_cnt) if sum(bwd_cnt.values()) >= MIN_OCC else float("nan")
        fwd_overall.append(fwd_h)
        bwd_overall.append(bwd_h)

    # ── per-char mean slot entropy ──────────────────────────────────────────
    char_slots = per_char_slot_entropy(tokens)
    char_mean_ent = {ch: float(np.nanmean(vals))
                     for ch, vals in char_slots.items() if vals}
    char_sorted = sorted(char_mean_ent, key=char_mean_ent.get)

    # ── bigram transition ───────────────────────────────────────────────────
    chars_t, trans_mat = bigram_transition(tokens, slot=0)

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Per-slot Shannon entropy by word length",
            "Dominant EVA character per slot (lengths 2–5)",
            "Conditional slot entropy H(c_k | c_{k-1})",
            "Per-EVA-char mean positional entropy (ascending)",
            "Forward vs backward slot entropy",
            "Char→char bigram transition probability (slot 0→1)",
        ],
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
        specs=[
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
        ],
    )

    # ── heatmap per-slot entropy ─────────────────────────────────────────────
    slot_labels = [str(s) for s in range(MAX_LEN)]
    fig.add_trace(go.Heatmap(
        z=H_mat,
        x=slot_labels,
        y=[str(L) for L in lengths],
        colorscale="Viridis",
        colorbar=dict(x=0.45, len=0.30, title="H (bits)"),
        hovertemplate="len=%{y} slot=%{x}: H=%{z:.3f}<extra></extra>",
        showscale=True,
    ), row=1, col=1)

    # ── dominant char scatter (lengths 2..5) ─────────────────────────────────
    colors4 = ["#1565c0", "#e53935", "#2e7d32", "#f57f17"]
    for li, L in enumerate(range(2, 6)):
        row_li = li  # index in lengths list
        xs, ys, texts = [], [], []
        for slot in range(L):
            h = H_mat[row_li, slot]
            if not math.isnan(h):
                xs.append(slot)
                ys.append(h)
                texts.append(dom_char_mat[row_li][slot])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers+text",
            text=texts, textposition="top center",
            textfont=dict(size=8),
            marker=dict(color=colors4[li], size=10),
            name=f"len={L}",
            hovertemplate=f"len={L} slot=%{{x}}: H=%{{y:.3f}} dom=%{{text}}<extra></extra>",
        ), row=1, col=2)

    # ── conditional entropy curve ────────────────────────────────────────────
    valid_k   = [k+1 for k, h in enumerate(cond_ent) if not math.isnan(h)]
    valid_hc  = [h   for h in cond_ent if not math.isnan(h)]
    fig.add_trace(go.Scatter(
        x=valid_k, y=valid_hc,
        mode="lines+markers",
        marker=dict(size=8, color="#6a1b9a"),
        line=dict(color="#6a1b9a", width=2),
        showlegend=False,
        hovertemplate="slot %{x}: H(c_k|c_{k-1})=%{y:.3f} bits<extra></extra>",
    ), row=2, col=1)

    # ── per-char mean entropy bar ────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=char_sorted,
        y=[char_mean_ent[c] for c in char_sorted],
        marker_color="#00838f",
        showlegend=False,
        hovertemplate="%{x}: mean H=%{y:.3f}<extra></extra>",
    ), row=2, col=2)

    # ── forward vs backward ──────────────────────────────────────────────────
    valid_slots = list(range(MAX_LEN))
    fig.add_trace(go.Scatter(
        x=valid_slots, y=fwd_overall,
        mode="lines+markers", name="forward",
        marker=dict(size=7, color="#1565c0"),
        line=dict(color="#1565c0"),
        hovertemplate="slot %{x}: fwd H=%{y:.3f}<extra></extra>",
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=valid_slots, y=bwd_overall,
        mode="lines+markers", name="backward",
        marker=dict(size=7, color="#e53935"),
        line=dict(color="#e53935"),
        hovertemplate="slot %{x}: bwd H=%{y:.3f}<extra></extra>",
    ), row=3, col=1)

    # ── bigram transition heatmap ────────────────────────────────────────────
    fig.add_trace(go.Heatmap(
        z=trans_mat,
        x=chars_t,
        y=chars_t,
        colorscale="Blues",
        colorbar=dict(x=0.97, len=0.30, title="P(c₁|c₀)"),
        hovertemplate="c₀=%{y} → c₁=%{x}: P=%{z:.3f}<extra></extra>",
        showscale=True,
    ), row=3, col=2)

    fig.update_layout(
        title="EVA character position entropy — Voynich Manuscript word structure",
        width=1500, height=1050,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="group",
        legend=dict(orientation="v", x=1.01, font_size=9),
    )
    fig.update_xaxes(title_text="character slot (0=first)", row=1, col=1)
    fig.update_yaxes(title_text="word length", row=1, col=1)
    fig.update_xaxes(title_text="character slot (0=first)", row=1, col=2)
    fig.update_yaxes(title_text="H (bits)", row=1, col=2)
    fig.update_xaxes(title_text="position k", row=2, col=1)
    fig.update_yaxes(title_text="H(c_k | c_{k-1}) bits", row=2, col=1)
    fig.update_xaxes(title_text="EVA character", row=2, col=2)
    fig.update_yaxes(title_text="mean positional H (bits)", row=2, col=2)
    fig.update_xaxes(title_text="slot", row=3, col=1)
    fig.update_yaxes(title_text="H (bits)", row=3, col=1)
    fig.update_xaxes(title_text="character at slot 1", row=3, col=2)
    fig.update_yaxes(title_text="character at slot 0", row=3, col=2)
    return fig


def main():
    print("Loading data…")
    tokens = load()
    print(f"  {len(tokens):,} tokens")

    print("Building slot distributions (forward)…")
    fwd_dist = slot_distributions(tokens)
    print("Building slot distributions (backward)…")
    bwd_dist = backward_slot_distributions(tokens)

    print("Computing conditional slot entropy H(c_k | c_{k-1})…")
    cond_ent = conditional_slot_entropy(tokens)
    for k, h in enumerate(cond_ent, start=1):
        if not math.isnan(h):
            print(f"  H(c_{k+1} | c_{k}) = {h:.4f} bits")

    # per-slot entropy summary (collapsed across lengths)
    print("\nOverall per-slot entropy (forward, all lengths):")
    for slot in range(MAX_LEN):
        cnt: Counter = Counter()
        for L in range(2, MAX_LEN + 1):
            cnt += fwd_dist.get((L, slot), Counter())
        total = sum(cnt.values())
        if total >= MIN_OCC:
            h = shannon(cnt)
            dom = cnt.most_common(1)[0]
            print(f"  slot {slot}: H={h:.3f} bits  dom={dom[0]}({dom[1]/total:.1%})")

    # save CSV
    rows = []
    for (L, slot), cnt in fwd_dist.items():
        total = sum(cnt.values())
        if total < MIN_OCC:
            continue
        h = shannon(cnt)
        dom = cnt.most_common(1)
        rows.append({
            "word_length": L,
            "slot": slot,
            "n_tokens": total,
            "entropy_bits": h,
            "dominant_char": dom[0][0] if dom else "",
            "dominant_freq": dom[0][1] / total if dom else 0.0,
        })
    pd.DataFrame(rows).sort_values(["word_length", "slot"]).to_csv(
        DATA / "char_position_entropy.csv", index=False
    )
    print(f"\nSaved → {DATA / 'char_position_entropy.csv'}")

    print("Building figure…")
    fig = build_figure(tokens, fwd_dist, bwd_dist, cond_ent)
    out = "char_position_entropy.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
