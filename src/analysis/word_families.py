"""
FastText-based morphological word-family extraction.

Uses cosine similarity in FastText embedding space to cluster words into
morphological families (shared prefix/suffix/stem patterns).  Connected
components in a similarity graph (threshold = 0.70) define each family.

Outputs:
  - Console: top families sorted by family size × max member frequency
  - word_families.html: interactive treemap of all families

Usage:  python3 word_families.py [--threshold T] [--min-freq N]
        defaults: T=0.70, N=5
"""

import sys
import json
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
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


def load(min_freq: int):
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    ft_emb = np.load(DATA / "embeddings_ft.npy").astype(np.float32)
    norms  = np.linalg.norm(ft_emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    ft_emb /= norms

    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    eligible = [w for w in words if w in stats.index and stats.loc[w, "frequency"] >= min_freq]
    idxs     = [vocab[w] for w in eligible]
    vecs     = ft_emb[idxs]

    return eligible, vecs, stats, vocab


def longest_common_substr(words: list[str]) -> str:
    if not words:
        return ""
    s = words[0]
    for w in words[1:]:
        new = ""
        for length in range(len(s), 0, -1):
            for start in range(len(s) - length + 1):
                sub = s[start:start + length]
                if sub in w and len(sub) > len(new):
                    new = sub
        s = new
        if not s:
            break
    return s


def find_families(vecs: np.ndarray, threshold: float) -> list[list[int]]:
    """Single-linkage hierarchical clustering at cosine similarity ≥ threshold."""
    sim  = vecs @ vecs.T
    dist = np.clip(1.0 - sim, 0, 2)
    cond = squareform(dist, checks=False)
    Z    = linkage(cond, method="single")
    labels = fcluster(Z, t=1.0 - threshold, criterion="distance")
    groups: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        groups[lab].append(i)
    return list(groups.values())


def build_treemap(families, words, stats) -> go.Figure:
    labels, parents, values, colors, hovers = [], [], [], [], []

    sorted_fams = sorted(families, key=lambda g: -sum(
        stats.loc[words[i], "frequency"] if words[i] in stats.index else 0
        for i in g
    ))

    for fam_idx, group in enumerate(sorted_fams[:60]):  # top 60 families
        group_words = [words[i] for i in group]
        core = longest_common_substr(group_words) or group_words[0]
        root_freq = sum(
            stats.loc[w, "frequency"] if w in stats.index else 0
            for w in group_words
        )
        fam_label = f'"{core}*" ({len(group)})'
        fam_color = "#e0e0e0"
        labels.append(fam_label)
        parents.append("")
        values.append(root_freq)
        colors.append(fam_color)
        hovers.append(f"<b>Family: {fam_label}</b><br>"
                      f"{len(group)} members<br>"
                      f"total freq: {root_freq}")

        for i in group:
            w = words[i]
            freq = int(stats.loc[w, "frequency"]) if w in stats.index else 0
            sec  = stats.loc[w, "primary_section"] if w in stats.index else "Unknown"
            labels.append(w)
            parents.append(fam_label)
            values.append(max(freq, 1))
            colors.append(SECTION_COLORS.get(sec, "#9e9e9e"))
            hovers.append(f"<b>{w}</b><br>freq: {freq}<br>section: {sec}")

    fig = go.Figure(go.Treemap(
        labels=labels,
        parents=parents,
        values=values,
        marker=dict(colors=colors, line=dict(width=0.5, color="white")),
        customdata=hovers,
        hovertemplate="%{customdata}<extra></extra>",
        textinfo="label+value",
        branchvalues="total",
    ))
    fig.update_layout(
        title="Voynich morphological word families (FastText similarity graph, coloured by section)",
        width=1300, height=900,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig


def main():
    threshold = 0.85
    min_freq  = 5
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--threshold" and i + 1 < len(args):
            threshold = float(args[i + 1])
        if a == "--min-freq" and i + 1 < len(args):
            min_freq = int(args[i + 1])

    print(f"Loading words (min_freq={min_freq})…")
    words, vecs, stats, vocab = load(min_freq)
    print(f"  {len(words)} eligible words")

    print(f"Finding families (threshold={threshold})…")
    families = find_families(vecs, threshold)

    multi = [g for g in families if len(g) > 1]
    singletons = len(families) - len(multi)
    print(f"  {len(multi)} multi-word families, {singletons} singletons")

    # sort by total family frequency
    def fam_total_freq(g):
        return sum(int(stats.loc[words[i], "frequency"])
                   if words[i] in stats.index else 0 for i in g)

    multi.sort(key=lambda g: -fam_total_freq(g))

    print(f"\nTop 20 morphological families:")
    for g in multi[:20]:
        group_words = [words[i] for i in g]
        group_freqs = [
            int(stats.loc[w, "frequency"]) if w in stats.index else 0
            for w in group_words
        ]
        total = sum(group_freqs)
        # find dominant section
        secs = [stats.loc[w, "primary_section"] if w in stats.index else "?"
                for w in group_words]
        dom_sec = Counter(secs).most_common(1)[0][0]
        core = longest_common_substr(group_words)
        # sort members by frequency
        members_sorted = sorted(zip(group_words, group_freqs), key=lambda x: -x[1])
        top_members = "  ".join(f"{w}({f})" for w, f in members_sorted[:6])
        print(f"  [{len(g):3d} members | tot={total:5d} | {dom_sec:<16}]  "
              f'core="{core}"  →  {top_members}')

    # save per-word family assignments
    all_families = families  # includes singletons
    all_families.sort(key=lambda g: -fam_total_freq(g))
    rows = []
    for fam_id, g in enumerate(all_families):
        group_words = [words[i] for i in g]
        core = longest_common_substr(group_words) if len(g) > 1 else group_words[0]
        for w in group_words:
            rows.append({"word": w, "family_id": fam_id,
                         "family_size": len(g), "family_core": core})
    fam_df = pd.DataFrame(rows)
    fam_csv = DATA / "word_families.csv"
    fam_df.to_csv(fam_csv, index=False)
    print(f"\nFamily assignments → {fam_csv}  ({len(rows)} words)")

    print("\nBuilding treemap…")
    fig = build_treemap(multi, words, stats)
    out = "word_families.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
