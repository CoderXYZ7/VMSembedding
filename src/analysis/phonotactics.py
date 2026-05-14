"""
EVA phonotactic pattern analysis for the Voynich Manuscript.

Examines which character n-gram transitions are statistically over- or
under-represented relative to a character-unigram null model, exposing
phonotactic constraints (forbidden/preferred character sequences) and
positional biases (which characters prefer word-initial / word-final positions).

Analyses:
  1. Character positional bias — normalised frequency at positions
     0,1,2 from start and 0,1,2 from end across all words
  2. Trigram log-odds vs independence — which 3-char sequences are far
     from expected under the unigram model (strongest attractor / repulsor)
  3. Allowed vs forbidden transitions — character bigram transition matrix
     heat-annotated with log2(observed/expected), with cells that
     never occur marked separately
  4. Word-shape syllable templates — CV structure of each word position
     (C = consonant-like, V = vowel-like, G = glyph-like qo/ch/sh digraphs)
     revealing canonical Voynich word "syllable" templates

Output: phonotactics.html   data/phonotactics_trigrams.csv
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

EVA_CHARS = list("acdefghiklmnopqrstvxyz")
# Broad phonological class assignment for EVA characters
# V = vowel-like, C = consonant-like, D = digraph-initial
CHAR_CLASS = {
    "a": "V", "e": "V", "i": "V", "o": "V",
    "y": "G",  # semi-vowel / gallows complement
    "c": "D", "s": "D",  # digraph-initial (ch, sh, ct, etc.)
    "q": "D",            # always followed by 'o'
    "h": "C",
    "d": "C", "f": "C", "g": "C", "k": "C", "l": "C",
    "m": "C", "n": "C", "p": "C", "r": "C", "t": "C",
    "v": "C", "x": "C", "z": "C",
}


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    # flatten to word list, strip anything not in EVA alphabet
    all_words = []
    for sent in sents:
        for w in sent:
            cleaned = "".join(c for c in w if c in CHAR_CLASS)
            if len(cleaned) >= 2:
                all_words.append(cleaned)
    return all_words


def char_unigram(words: list[str]) -> dict[str, float]:
    cnt = Counter()
    for w in words:
        cnt.update(w)
    total = sum(cnt.values())
    return {c: cnt[c] / total for c in EVA_CHARS}


def positional_bias(words: list[str]) -> pd.DataFrame:
    """Relative frequency of each EVA char at positions 0,1,2 from start/end."""
    max_pos = 3
    # from-start and from-end position counts
    pos_cnt_s = defaultdict(lambda: Counter())  # pos -> char counter
    pos_cnt_e = defaultdict(lambda: Counter())
    for w in words:
        for p in range(min(max_pos, len(w))):
            pos_cnt_s[p][w[p]] += 1
        for p in range(min(max_pos, len(w))):
            pos_cnt_e[p][w[-(p + 1)]] += 1

    rows = []
    for direction, pos_cnt in [("start", pos_cnt_s), ("end", pos_cnt_e)]:
        for pos, cnt in pos_cnt.items():
            total = sum(cnt.values())
            for c in EVA_CHARS:
                rows.append({
                    "char": c, "direction": direction, "position": pos,
                    "freq": cnt.get(c, 0) / total if total else 0,
                })
    return pd.DataFrame(rows)


def bigram_logodds(words: list[str], unigram: dict) -> pd.DataFrame:
    """Bigram observed vs expected log2-odds matrix (EVA_CHARS × EVA_CHARS)."""
    bi_cnt = Counter()
    total_bi = 0
    for w in words:
        for i in range(len(w) - 1):
            a, b = w[i], w[i + 1]
            if a in CHAR_CLASS and b in CHAR_CLASS:
                bi_cnt[(a, b)] += 1
                total_bi += 1

    rows = []
    for a in EVA_CHARS:
        for b in EVA_CHARS:
            obs = bi_cnt.get((a, b), 0)
            exp = unigram.get(a, 0) * unigram.get(b, 0) * total_bi
            if obs == 0 and exp < 0.5:
                logodds = float("nan")  # unattested AND not expected
            elif obs == 0:
                logodds = -6.0         # forbidden (expected but zero)
            elif exp == 0:
                logodds = 6.0          # impossible under model but observed
            else:
                logodds = math.log2(obs / exp)
            rows.append({"from": a, "to": b, "obs": obs, "exp": exp,
                          "logodds": logodds})
    return pd.DataFrame(rows)


def trigram_extremes(words: list[str], unigram: dict,
                     top_n: int = 20) -> pd.DataFrame:
    """Top over- and under-represented trigrams."""
    tri_cnt = Counter()
    total_tri = 0
    for w in words:
        for i in range(len(w) - 2):
            tri = w[i:i + 3]
            if all(c in CHAR_CLASS for c in tri):
                tri_cnt[tri] += 1
                total_tri += 1

    rows = []
    for tri, obs in tri_cnt.items():
        exp = (unigram.get(tri[0], 1e-9) *
               unigram.get(tri[1], 1e-9) *
               unigram.get(tri[2], 1e-9)) * total_tri
        logodds = math.log2(max(obs, 0.5) / max(exp, 0.5))
        rows.append({"trigram": tri, "obs": obs, "exp": round(exp, 2),
                     "logodds": logodds})
    df = pd.DataFrame(rows)
    df = df[df["obs"] >= 5]  # minimum count
    return df.sort_values("logodds", ascending=False)


def word_shape(w: str) -> str:
    """CV template: V vowel, C consonant, D digraph-initial, G gallows."""
    return "".join(CHAR_CLASS.get(c, "?") for c in w)


def shape_distribution(words: list[str], top_n: int = 30) -> pd.DataFrame:
    shapes = Counter(word_shape(w) for w in words)
    df = pd.DataFrame(shapes.most_common(top_n),
                      columns=["shape", "count"])
    df["length"] = df["shape"].str.len()
    return df


def build_figure(pos_df: pd.DataFrame, bi_df: pd.DataFrame,
                 tri_df: pd.DataFrame, shape_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Word-initial positional bias (pos 0–2)",
            "Word-final positional bias (pos −1 to −3)",
            "Top over-represented trigrams",
            "Bigram log₂(obs/exp) — EVA transition heatmap",
            "Top under-represented trigrams",
            "Word CV-shape frequency (top 30)",
        ],
        vertical_spacing=0.16,
        horizontal_spacing=0.08,
        specs=[[{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
               [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}]],
    )

    # ── word-initial positional bias ─────────────────────────────────────
    for pos in [0, 1, 2]:
        sub = pos_df[(pos_df["direction"] == "start") & (pos_df["position"] == pos)]
        sub = sub.sort_values("char")
        fig.add_trace(go.Bar(
            x=sub["char"], y=sub["freq"],
            name=f"pos {pos}",
            legendgroup=f"start{pos}",
            offsetgroup=pos,
            showlegend=(pos == 0),
            marker_color=["#1565c0", "#e53935", "#2e7d32"][pos],
            hovertemplate=f"pos {pos} %{{x}}: %{{y:.3f}}<extra></extra>",
        ), row=1, col=1)

    # ── word-final positional bias ────────────────────────────────────────
    for pos in [0, 1, 2]:
        sub = pos_df[(pos_df["direction"] == "end") & (pos_df["position"] == pos)]
        sub = sub.sort_values("char")
        fig.add_trace(go.Bar(
            x=sub["char"], y=sub["freq"],
            name=f"pos −{pos+1}",
            legendgroup=f"end{pos}",
            offsetgroup=pos,
            showlegend=False,
            marker_color=["#1565c0", "#e53935", "#2e7d32"][pos],
            hovertemplate=f"pos −{pos+1} %{{x}}: %{{y:.3f}}<extra></extra>",
        ), row=1, col=2)

    # ── over-represented trigrams ─────────────────────────────────────────
    top = tri_df.head(20)
    fig.add_trace(go.Bar(
        x=top["trigram"], y=top["logodds"],
        marker_color="#1565c0",
        hovertemplate="%{x}: log₂odds=%{y:.2f}  obs=%{customdata}<extra></extra>",
        customdata=top["obs"],
        showlegend=False,
    ), row=1, col=3)

    # ── bigram heatmap ────────────────────────────────────────────────────
    mat = bi_df.pivot(index="from", columns="to", values="logodds")
    mat = mat.reindex(index=EVA_CHARS, columns=EVA_CHARS)
    # replace NaN (unattested+unexpected) with -8 for display
    z = mat.values.copy()
    z_display = np.where(np.isnan(z), -8.0, z)
    fig.add_trace(go.Heatmap(
        z=z_display,
        x=EVA_CHARS, y=EVA_CHARS,
        colorscale="RdBu",
        zmid=0,
        colorbar=dict(x=0.65, len=0.45, title="log₂(O/E)"),
        hovertemplate="from %{y} → %{x}: log₂(O/E)=%{z:.2f}<extra></extra>",
    ), row=2, col=1)

    # ── under-represented trigrams ────────────────────────────────────────
    bot = tri_df[tri_df["obs"] >= 5].nsmallest(20, "logodds")
    fig.add_trace(go.Bar(
        x=bot["trigram"], y=bot["logodds"],
        marker_color="#e53935",
        hovertemplate="%{x}: log₂odds=%{y:.2f}  obs=%{customdata}<extra></extra>",
        customdata=bot["obs"],
        showlegend=False,
    ), row=2, col=2)

    # ── word CV-shape distribution ────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=shape_df["shape"], y=shape_df["count"],
        marker_color=shape_df["length"].map(
            lambda l: ["#b3e5fc", "#0288d1", "#01579b",
                       "#004d40", "#263238"][min(l - 1, 4)]
        ),
        hovertemplate="%{x}: %{y}<extra></extra>",
        showlegend=False,
    ), row=2, col=3)

    fig.update_layout(
        title="EVA phonotactic patterns — positional bias, trigram log-odds, CV-shape templates",
        width=1500, height=820,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="group",
    )
    fig.update_xaxes(tickfont=dict(size=9))
    fig.update_xaxes(tickangle=45, row=1, col=3)
    fig.update_xaxes(tickangle=45, row=2, col=2)
    fig.update_xaxes(tickangle=45, row=2, col=3)
    fig.update_yaxes(title_text="relative freq", row=1, col=1)
    fig.update_yaxes(title_text="relative freq", row=1, col=2)
    fig.update_yaxes(title_text="log₂(obs/exp)", row=1, col=3)
    fig.update_yaxes(title_text="log₂(obs/exp)", row=2, col=2)
    fig.update_yaxes(title_text="count", row=2, col=3)
    return fig


def main():
    print("Loading word list…")
    words = load()
    print(f"  {len(words):,} words")

    unigram = char_unigram(words)

    print("Computing positional bias…")
    pos_df = positional_bias(words)

    print("Computing bigram log-odds…")
    bi_df = bigram_logodds(words, unigram)

    print("Computing trigram extremes…")
    tri_df = trigram_extremes(words, unigram)
    top5 = tri_df.head(5)
    bot5 = tri_df[tri_df["obs"] >= 5].nsmallest(5, "logodds")
    print("  Over-represented:", ", ".join(f"{r.trigram}({r.logodds:.1f})"
                                           for _, r in top5.iterrows()))
    print("  Under-represented:", ", ".join(f"{r.trigram}({r.logodds:.1f})"
                                            for _, r in bot5.iterrows()))

    tri_df.to_csv(DATA / "phonotactics_trigrams.csv", index=False)

    print("Computing word CV-shape distribution…")
    shape_df = shape_distribution(words)
    print(f"  Top shape: {shape_df.iloc[0]['shape']} ({shape_df.iloc[0]['count']})")

    print("Building figure…")
    fig = build_figure(pos_df, bi_df, tri_df, shape_df)
    out = "phonotactics.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
