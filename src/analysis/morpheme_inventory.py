"""
EVA morpheme inventory via character n-gram over-representation.

Identifies candidate morpheme boundaries by finding character bigrams and
trigrams that are significantly over- or under-represented compared to a
unigram independence baseline (log-odds from char_bigrams.csv).

Then segments the vocabulary into hypothetical morphemes using a greedy
maximum-likelihood approach on the character transition matrix and maps
each morpheme candidate to the words it appears in.

Outputs:
  - Console: candidate morpheme inventory with frequency and word counts
  - data/morpheme_candidates.csv
  - morpheme_inventory.html  — treemap of morpheme families by frequency

Usage:  python3 morpheme_inventory.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
import plotly.graph_objects as go
import plotly.offline as offline

DATA = Path("data")

# Characters that are "sticky" (strongly prefer to bond with next char)
# derived from log-odds > 2 in char_bigrams.csv
HIGH_BOND_PAIRS = frozenset([
    ("c", "h"), ("s", "h"), ("a", "i"), ("i", "n"), ("q", "o"),
    ("e", "e"), ("i", "i"), ("o", "k"), ("c", "k"),
])

# Characters that signal likely morpheme boundaries (low log-odds with successor)
BREAK_CHARS = frozenset(["y", "l", "r", "m", "n"])


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    bi_df = pd.read_csv(DATA / "char_bigrams.csv")
    # build log-odds lookup
    logo: dict[tuple, float] = {}
    for _, row in bi_df.iterrows():
        logo[(row["c1"], row["c2"])] = float(row["log_odds"]) if pd.notna(row["log_odds"]) else 0.0

    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    freq_map = stats["frequency"].to_dict()
    return words_ordered, logo, freq_map


def segment_word(word: str, logo: dict[tuple, float],
                 bond_threshold: float = 1.5) -> list[str]:
    """
    Greedy segmentation: insert a boundary between position i and i+1
    if log_odds(w[i], w[i+1]) < bond_threshold.
    Returns list of segments.
    """
    if len(word) <= 2:
        return [word]
    segments = []
    start = 0
    for i in range(len(word) - 1):
        c1, c2 = word[i], word[i + 1]
        lo = logo.get((c1, c2), 0.0)
        if lo < bond_threshold:
            seg = word[start:i + 1]
            if seg:
                segments.append(seg)
            start = i + 1
    segments.append(word[start:])
    return [s for s in segments if s]


def build_inventory(words: list[str], logo: dict[tuple, float],
                    freq_map: dict[str, int],
                    min_freq: int = 5) -> pd.DataFrame:
    morph_words:  dict[str, list[str]] = defaultdict(list)
    morph_freq:   Counter = Counter()

    for w in words:
        word_freq = freq_map.get(w, 0)
        segs = segment_word(w, logo)
        for seg in segs:
            morph_words[seg].append(w)
            morph_freq[seg] += word_freq

    rows = []
    for morph, freq in morph_freq.items():
        wds = morph_words[morph]
        if len(wds) < 2 or freq < min_freq:
            continue
        rows.append({
            "morpheme":   morph,
            "length":     len(morph),
            "total_freq": freq,
            "n_words":    len(wds),
            "example_words": ", ".join(sorted(wds, key=lambda w: -freq_map.get(w, 0))[:6]),
        })
    return pd.DataFrame(rows).sort_values("total_freq", ascending=False).reset_index(drop=True)


def build_figure(inv: pd.DataFrame) -> go.Figure:
    top = inv.head(80)
    fig = go.Figure(go.Treemap(
        labels=top["morpheme"],
        parents=[""] * len(top),
        values=top["total_freq"],
        customdata=list(zip(top["n_words"], top["example_words"], top["length"])),
        hovertemplate=(
            "<b>%{label}</b><br>"
            "total freq: %{value:,}<br>"
            "n_words: %{customdata[0]}<br>"
            "length: %{customdata[2]}<br>"
            "examples: %{customdata[1]}<extra></extra>"
        ),
        textinfo="label+value",
        marker=dict(
            colorscale="Teal",
            colors=top["n_words"],
            colorbar=dict(title="n words"),
            showscale=True,
        ),
    ))
    fig.update_layout(
        title="EVA morpheme candidates — treemap sized by total frequency, coloured by word count",
        width=1200, height=800,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig


def print_summary(inv: pd.DataFrame):
    print(f"\nMorpheme inventory: {len(inv)} candidates (n_words≥2, freq≥5)")
    print(f"\n  Top 30 by total frequency:")
    print(f"  {'morpheme':<14}  freq     n_words  examples")
    for _, r in inv.head(30).iterrows():
        print(f"  {r['morpheme']:<14}  {int(r['total_freq']):7,}  "
              f"{int(r['n_words']):5d}    {r['example_words']}")

    # length distribution
    print(f"\n  Length distribution of morpheme candidates:")
    for length, grp in inv.groupby("length"):
        print(f"    len={length}  n={len(grp):4d}  "
              f"top: {', '.join(grp.head(5)['morpheme'])}")


def main():
    print("Loading vocabulary and character bigrams…")
    words, logo, freq_map = load()
    print(f"  {len(words)} words, {len(logo)} bigram log-odds loaded")

    print("Segmenting vocabulary…")
    inv = build_inventory(words, logo, freq_map)

    print_summary(inv)

    inv.to_csv(DATA / "morpheme_candidates.csv", index=False)
    print(f"\nSaved data/morpheme_candidates.csv ({len(inv)} rows)")

    print("Building figure…")
    fig = build_figure(inv)
    out = "morpheme_inventory.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
