"""
Line-level entropy and coherence analysis for the Voynich Manuscript.

Examines how information distributes along manuscript lines and how
consecutive lines relate to each other:

  1. Positional word entropy — at each intra-line slot (position 0, 1, 2, …
     and from-end −1, −2, −3) what is the Shannon entropy of word choices?
     Low entropy = predictable slot (grammar/template); high = free content.

  2. Line-length distribution — histogram + section breakdown; are lines
     suspiciously uniform in length within sections?

  3. Adjacent-line vocabulary overlap — for each consecutive pair of lines,
     compute Jaccard similarity of word sets; compare to random pairs sampled
     from the same section.  Tests whether nearby lines share vocabulary more
     than chance.

  4. Line-initial bigram coherence — do consecutive first-words of adjacent
     lines form predictable bigrams?  Measured by PMI of (line[i][0], line[i+1][0]).

  5. Repetition rate — fraction of each line's words that also appear in the
     previous line; plotted across folio index to detect copy-formula regions.

Output: line_entropy.html   data/line_entropy.csv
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
MIN_LINE_LEN = 3   # discard lines shorter than 3 words for slot analysis
N_RANDOM_PAIRS = 5000  # random baseline pairs for Jaccard comparison


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    return sents, meta


def positional_entropy(sents: list, max_slot: int = 8) -> pd.DataFrame:
    """Shannon entropy of the word distribution at each line slot."""
    slot_cnt_fwd = defaultdict(Counter)  # slot → word counter (from start)
    slot_cnt_rev = defaultdict(Counter)  # slot → word counter (from end)
    for sent in sents:
        if len(sent) < MIN_LINE_LEN:
            continue
        for pos, w in enumerate(sent):
            if pos < max_slot:
                slot_cnt_fwd[pos][w] += 1
        for pos, w in enumerate(reversed(sent)):
            if pos < max_slot:
                slot_cnt_rev[pos][w] += 1

    rows = []
    for direction, slot_cnt in [("forward", slot_cnt_fwd),
                                  ("reverse", slot_cnt_rev)]:
        for slot in range(max_slot):
            cnt = slot_cnt[slot]
            if not cnt:
                continue
            total = sum(cnt.values())
            p = np.array(list(cnt.values())) / total
            h = float(-np.sum(p * np.log2(p + 1e-12)))
            rows.append({
                "direction": direction, "slot": slot,
                "entropy": h, "n_distinct": len(cnt), "n_total": total,
            })
    return pd.DataFrame(rows)


def line_lengths(sents: list, meta: pd.DataFrame) -> pd.DataFrame:
    """Line length with section label from metadata."""
    # build line_idx → section mapping
    line_sec = (meta.drop_duplicates("line_idx")
                .set_index("line_idx")["section"]
                .to_dict())
    rows = []
    for idx, sent in enumerate(sents):
        sec = line_sec.get(idx, "Unknown")
        rows.append({"line_idx": idx, "length": len(sent), "section": sec})
    return pd.DataFrame(rows)


def adjacent_jaccard(sents: list, meta: pd.DataFrame,
                     n_random: int = N_RANDOM_PAIRS) -> dict:
    """Adjacent vs random-pair Jaccard similarity of word sets."""
    line_sec = (meta.drop_duplicates("line_idx")
                .set_index("line_idx")["section"]
                .to_dict())

    adj_j = []
    for i in range(len(sents) - 1):
        a, b = set(sents[i]), set(sents[i + 1])
        if not a or not b:
            continue
        j = len(a & b) / len(a | b)
        sec = line_sec.get(i, "Unknown")
        adj_j.append({"jaccard": j, "section": sec, "type": "adjacent"})

    rng = np.random.default_rng(42)
    rand_j = []
    n = len(sents)
    for _ in range(n_random):
        i, j = rng.choice(n, 2, replace=False)
        a, b = set(sents[i]), set(sents[j])
        if not a or not b:
            continue
        jac = len(a & b) / len(a | b)
        rand_j.append({"jaccard": jac, "type": "random"})

    adj_df  = pd.DataFrame(adj_j)
    rand_df = pd.DataFrame(rand_j)
    return {"adjacent": adj_df, "random": rand_df}


def repetition_rate(sents: list, meta: pd.DataFrame) -> pd.DataFrame:
    """Fraction of a line's words that appeared in the previous line."""
    line_sec = (meta.drop_duplicates("line_idx")
                .set_index("line_idx")["section"]
                .to_dict())
    rows = []
    for i in range(1, len(sents)):
        prev = set(sents[i - 1])
        curr = sents[i]
        if not curr or not prev:
            continue
        rep = sum(1 for w in curr if w in prev) / len(curr)
        rows.append({
            "line_idx": i,
            "rep_rate": rep,
            "section": line_sec.get(i, "Unknown"),
        })
    return pd.DataFrame(rows)


def line_initial_pmi(sents: list, top_n: int = 15) -> pd.DataFrame:
    """PMI of (first word of line i, first word of line i+1)."""
    unigram_cnt: Counter = Counter()
    bigram_cnt:  Counter = Counter()
    for i, sent in enumerate(sents):
        if sent:
            unigram_cnt[sent[0]] += 1
        if i < len(sents) - 1 and sents[i] and sents[i + 1]:
            bigram_cnt[(sents[i][0], sents[i + 1][0])] += 1

    total_u = sum(unigram_cnt.values())
    total_b = sum(bigram_cnt.values())
    rows = []
    for (a, b), cnt in bigram_cnt.items():
        if cnt < 3:
            continue
        pa  = unigram_cnt[a] / total_u
        pb  = unigram_cnt[b] / total_u
        pab = cnt / total_b
        pmi = math.log2(pab / (pa * pb + 1e-12))
        rows.append({"w1": a, "w2": b, "count": cnt, "pmi": pmi})
    df = pd.DataFrame(rows).sort_values("pmi", ascending=False)
    return df.head(top_n)


def build_figure(ent_df: pd.DataFrame, len_df: pd.DataFrame,
                 jac_dict: dict, rep_df: pd.DataFrame,
                 pmi_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Word entropy by line slot (forward)",
            "Word entropy by line slot (reverse / from end)",
            "Line-length distribution by section",
            "Adjacent vs random Jaccard similarity",
            "Repetition rate across folio lines",
            "Line-initial word PMI (consecutive first words)",
        ],
        vertical_spacing=0.16,
        horizontal_spacing=0.08,
    )

    COLORS = ["#1565c0", "#e53935", "#2e7d32", "#f57f17", "#6a1b9a", "#00838f", "#880e4f"]

    # ── forward slot entropy ────────────────────────────────────────────────
    fwd = ent_df[ent_df["direction"] == "forward"].sort_values("slot")
    fig.add_trace(go.Scatter(
        x=fwd["slot"], y=fwd["entropy"],
        mode="lines+markers",
        name="from-start", line=dict(color="#1565c0"),
        marker=dict(size=8),
        hovertemplate="slot %{x}: H=%{y:.3f} bits<extra></extra>",
    ), row=1, col=1)

    # ── reverse slot entropy ────────────────────────────────────────────────
    rev = ent_df[ent_df["direction"] == "reverse"].sort_values("slot")
    fig.add_trace(go.Scatter(
        x=rev["slot"], y=rev["entropy"],
        mode="lines+markers",
        name="from-end", line=dict(color="#e53935"),
        marker=dict(size=8),
        hovertemplate="pos −{x}−1: H=%{y:.3f} bits<extra></extra>",
        showlegend=True,
    ), row=1, col=2)

    # ── line length histograms per section ──────────────────────────────────
    sections = sorted(len_df["section"].unique())
    for k, sec in enumerate(sections):
        sub = len_df[len_df["section"] == sec]["length"]
        fig.add_trace(go.Histogram(
            x=sub, name=sec, nbinsx=20,
            marker_color=COLORS[k % len(COLORS)],
            opacity=0.65,
            hovertemplate=f"{sec}: %{{y}} lines of length %{{x}}<extra></extra>",
        ), row=1, col=3)

    # ── adjacent vs random Jaccard ──────────────────────────────────────────
    fig.add_trace(go.Histogram(
        x=jac_dict["adjacent"]["jaccard"],
        name="adjacent", nbinsx=30,
        marker_color="#1565c0", opacity=0.7,
        hovertemplate="adjacent Jaccard=%{x:.3f}: %{y}<extra></extra>",
    ), row=2, col=1)
    fig.add_trace(go.Histogram(
        x=jac_dict["random"]["jaccard"],
        name="random", nbinsx=30,
        marker_color="#e53935", opacity=0.5,
        hovertemplate="random Jaccard=%{x:.3f}: %{y}<extra></extra>",
    ), row=2, col=1)

    # ── repetition rate ─────────────────────────────────────────────────────
    window = 20
    rep_smooth = rep_df["rep_rate"].rolling(window, center=True).mean()
    fig.add_trace(go.Scatter(
        x=rep_df["line_idx"], y=rep_df["rep_rate"],
        mode="markers", marker=dict(color="#ccc", size=2),
        showlegend=False, hoverinfo="skip",
    ), row=2, col=2)
    fig.add_trace(go.Scatter(
        x=rep_df["line_idx"], y=rep_smooth,
        mode="lines", name=f"rolling({window})",
        line=dict(color="#1565c0", width=2),
        hovertemplate="line %{x}: rep=%{y:.3f}<extra></extra>",
    ), row=2, col=2)

    # ── line-initial PMI ────────────────────────────────────────────────────
    if not pmi_df.empty:
        labels = [f"{r.w1} → {r.w2}" for _, r in pmi_df.iterrows()]
        fig.add_trace(go.Bar(
            x=labels, y=pmi_df["pmi"].values,
            marker_color="#2e7d32",
            customdata=pmi_df["count"].values,
            hovertemplate="%{x}: PMI=%{y:.2f}  n=%{customdata}<extra></extra>",
            showlegend=False,
        ), row=2, col=3)

    fig.update_layout(
        title="Line-level entropy, coherence, and repetition analysis",
        width=1500, height=820,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="overlay",
        legend=dict(orientation="v", x=1.01),
    )
    fig.update_xaxes(title_text="slot (from line start)", row=1, col=1)
    fig.update_yaxes(title_text="Shannon entropy (bits)", row=1, col=1)
    fig.update_xaxes(title_text="slot (from line end)", row=1, col=2)
    fig.update_yaxes(title_text="Shannon entropy (bits)", row=1, col=2)
    fig.update_xaxes(title_text="line length (words)", row=1, col=3)
    fig.update_xaxes(title_text="Jaccard similarity", row=2, col=1)
    fig.update_xaxes(title_text="line index", row=2, col=2)
    fig.update_yaxes(title_text="repetition rate", row=2, col=2)
    fig.update_xaxes(tickangle=45, row=2, col=3)
    return fig


def main():
    print("Loading data…")
    sents, meta = load()

    print("Computing positional slot entropy…")
    ent_df = positional_entropy(sents)
    fwd = ent_df[ent_df["direction"] == "forward"].sort_values("slot")
    print("  Forward entropy:", " ".join(f"slot{r.slot}:{r.entropy:.2f}"
                                         for _, r in fwd.iterrows()))

    print("Computing line-length distribution…")
    len_df = line_lengths(sents, meta)
    print(f"  Mean length: {len_df['length'].mean():.2f}  "
          f"std: {len_df['length'].std():.2f}  "
          f"range: {len_df['length'].min()}–{len_df['length'].max()}")

    print("Computing adjacent vs random Jaccard…")
    jac_dict = adjacent_jaccard(sents, meta)
    adj_mean = jac_dict["adjacent"]["jaccard"].mean()
    rnd_mean = jac_dict["random"]["jaccard"].mean()
    print(f"  Adjacent mean Jaccard: {adj_mean:.4f}  Random: {rnd_mean:.4f}  "
          f"ratio: {adj_mean/rnd_mean:.2f}×")

    print("Computing repetition rate…")
    rep_df = repetition_rate(sents, meta)
    print(f"  Mean rep rate: {rep_df['rep_rate'].mean():.4f}")

    print("Computing line-initial PMI…")
    pmi_df = line_initial_pmi(sents)

    # save summary CSV
    ent_df.to_csv(DATA / "line_entropy.csv", index=False)
    print(f"  Saved → {DATA / 'line_entropy.csv'}")

    print("Building figure…")
    fig = build_figure(ent_df, len_df, jac_dict, rep_df, pmi_df)
    out = "line_entropy.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
