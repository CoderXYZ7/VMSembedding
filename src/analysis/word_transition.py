"""
First-order word transition network for the Voynich Manuscript.

Builds a directed weighted graph where each edge A → B carries the
conditional probability P(B | A) — i.e., how often word B immediately
follows word A.  Only the top-N most frequent words are shown; edge
weight threshold keeps the graph readable.

Nodes are sized by frequency, coloured by section.
Edge width and opacity scale with transition probability.

Usage:  python3 word_transition.py [--top N] [--min-prob P]
Output: word_transition.html
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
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


def load(top_n: int):
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    top_words = set(stats.nlargest(top_n, "frequency").index)
    sec_map   = stats["primary_section"].to_dict()
    freq_map  = stats["frequency"].to_dict()
    return sents, top_words, sec_map, freq_map


def count_transitions(sents: list, top_words: set) -> tuple[Counter, Counter]:
    """Return (bigram_counts, unigram_counts) restricted to top_words."""
    bigrams: Counter = Counter()
    unigrams: Counter = Counter()
    for sent in sents:
        filtered = [w for w in sent if w in top_words]
        for i, w in enumerate(filtered):
            unigrams[w] += 1
            if i + 1 < len(filtered):
                bigrams[w, filtered[i + 1]] += 1
    return bigrams, unigrams


def transition_probs(bigrams: Counter, unigrams: Counter,
                     min_prob: float) -> dict[tuple, float]:
    """P(B | A) = count(A→B) / count(A), filtered by min_prob."""
    probs = {}
    for (a, b), cnt in bigrams.items():
        p = cnt / unigrams[a]
        if p >= min_prob:
            probs[a, b] = p
    return probs


def spring_layout(words: list, probs: dict, seed: int = 42) -> dict[str, tuple]:
    """Simple force-directed layout using networkx."""
    try:
        import networkx as nx
        G = nx.DiGraph()
        G.add_nodes_from(words)
        for (a, b), p in probs.items():
            G.add_edge(a, b, weight=p)
        pos = nx.spring_layout(G, weight="weight", seed=seed, k=1.5)
        return {w: (float(pos[w][0]), float(pos[w][1])) for w in words if w in pos}
    except ImportError:
        # fallback: random positions
        rng = np.random.default_rng(seed)
        return {w: (float(rng.uniform()), float(rng.uniform())) for w in words}


def build_figure(pos: dict, words: list, probs: dict,
                 sec_map: dict, freq_map: dict) -> go.Figure:
    max_freq = max(freq_map.get(w, 1) for w in words)
    max_prob = max(probs.values()) if probs else 1.0

    # ── edge traces (one per opacity bucket for performance) ──────────────────
    edge_traces = []
    for (a, b), p in probs.items():
        if a not in pos or b not in pos:
            continue
        x0, y0 = pos[a]
        x1, y1 = pos[b]
        opacity = 0.15 + 0.65 * (p / max_prob)
        width   = 0.5 + 3.5 * (p / max_prob)
        # arrow approximation: draw line + small marker at destination
        edge_traces.append(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            mode="lines",
            line=dict(color=f"rgba(100,100,180,{opacity:.2f})", width=width),
            hoverinfo="skip", showlegend=False,
        ))

    # ── node traces (grouped by section) ─────────────────────────────────────
    node_traces = []
    grouped: dict[str, list] = defaultdict(list)
    for w in words:
        sec = sec_map.get(w, "Unknown")
        grouped[sec].append(w)

    for sec, color in SECTION_COLORS.items():
        ws = grouped.get(sec, [])
        if not ws:
            continue
        xs = [pos[w][0] for w in ws if w in pos]
        ys = [pos[w][1] for w in ws if w in pos]
        sizes = [6 + 20 * (freq_map.get(w, 1) / max_freq) for w in ws if w in pos]
        hover = [
            f"<b>{w}</b><br>section: {sec}<br>freq: {freq_map.get(w,0)}<br>"
            f"out-edges: {sum(1 for (a,_) in probs if a == w)}<br>"
            f"in-edges: {sum(1 for (_,b) in probs if b == w)}"
            for w in ws if w in pos
        ]
        node_traces.append(go.Scatter(
            x=xs, y=ys, mode="markers+text",
            name=sec,
            text=[w for w in ws if w in pos],
            textfont=dict(size=7, color="rgba(20,20,20,0.55)"),
            textposition="top center",
            marker=dict(color=color, size=sizes, opacity=0.85,
                        line=dict(width=1, color="white")),
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
        ))

    fig = go.Figure(data=edge_traces + node_traces)
    fig.update_layout(
        title=(f"Voynich first-order word transition network — "
               f"{len(words)} words, {len(probs)} edges"),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="white", paper_bgcolor="white",
        width=1200, height=900,
        margin=dict(l=20, r=20, t=70, b=20),
        legend=dict(itemsizing="constant"),
    )
    return fig


def print_summary(probs: dict, unigrams: Counter, top_words: set):
    print(f"\n  {len(top_words)} nodes, {len(probs)} directed edges")

    # out-degree stats
    out_deg: Counter = Counter()
    for a, _ in probs:
        out_deg[a] += 1
    print(f"\n  Top 15 words by out-degree (most diverse successors):")
    for w, d in out_deg.most_common(15):
        print(f"    {w:<18} out={d}")

    # highest probability transitions
    top_trans = sorted(probs.items(), key=lambda x: -x[1])
    print(f"\n  Top 20 highest-probability transitions:")
    for (a, b), p in top_trans[:20]:
        print(f"    {a} → {b:<18}  P={p:.3f}")


def main():
    top_n    = 120
    min_prob = 0.04
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--top"      and i + 1 < len(args): top_n    = int(args[i+1])
        if a == "--min-prob" and i + 1 < len(args): min_prob = float(args[i+1])

    print(f"Loading (top_n={top_n}, min_prob={min_prob})…")
    sents, top_words, sec_map, freq_map = load(top_n)

    print("Counting transitions…")
    bigrams, unigrams = count_transitions(sents, top_words)

    probs = transition_probs(bigrams, unigrams, min_prob)
    words = [w for w in top_words if w in unigrams]

    print_summary(probs, unigrams, top_words)

    print("Computing spring layout…")
    pos = spring_layout(words, probs)

    print("Building figure…")
    fig = build_figure(pos, words, probs, sec_map, freq_map)

    out = "word_transition.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
