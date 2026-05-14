"""
EVA prefix/suffix pattern analysis for the Voynich vocabulary.

Prints statistics about the most common prefix and suffix patterns,
their section distributions, and their embedding cluster coherence.

Usage:  python3 analyze.py
"""

import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

DATA = Path("data")


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    emb    = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms  = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = emb / norms
    stats  = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    return words, normed, stats


def cluster_coherence(indices: list[int], normed: np.ndarray) -> float:
    """Mean pairwise cosine similarity within a group (intra-cluster coherence)."""
    if len(indices) < 2:
        return float("nan")
    vecs = normed[indices]
    sim_matrix = vecs @ vecs.T
    n = len(indices)
    # exclude diagonal
    total = (sim_matrix.sum() - n) / (n * (n - 1))
    return float(total)


def ngram_analysis(words: list[str], stats: pd.DataFrame,
                   normed: np.ndarray, n: int, side: str,
                   top_k: int = 20):
    """Extract top-k most common n-char prefix or suffix patterns."""
    assert side in ("prefix", "suffix")

    pattern_data: dict[str, list] = {}
    for w in words:
        if len(w) < n:
            continue
        pat = w[:n] if side == "prefix" else w[-n:]
        pattern_data.setdefault(pat, []).append(w)

    # filter to patterns with >= 5 words
    pattern_data = {p: ws for p, ws in pattern_data.items() if len(ws) >= 5}

    rows = []
    for pat, ws in pattern_data.items():
        freq_total = sum(
            int(stats.loc[w, "frequency"]) if w in stats.index else 0
            for w in ws
        )
        sections = Counter(
            stats.loc[w, "primary_section"]
            for w in ws if w in stats.index
        )
        dom_section = sections.most_common(1)[0][0] if sections else "?"
        idxs = [words.index(w) for w in ws if w in words]
        coh  = cluster_coherence(idxs, normed) if len(idxs) >= 2 else float("nan")
        rows.append({
            "pattern":     pat,
            "word_count":  len(ws),
            "total_freq":  freq_total,
            "dom_section": dom_section,
            "coherence":   coh,
            "examples":    " · ".join(sorted(ws, key=lambda w: -(stats.loc[w, "frequency"] if w in stats.index else 0))[:6]),
        })

    df = pd.DataFrame(rows).sort_values("total_freq", ascending=False).head(top_k)
    return df


def suffix_diversity(words: list[str], stats: pd.DataFrame) -> pd.DataFrame:
    """For each 2-char prefix, how many distinct 2-char suffixes appear?"""
    data: dict[str, set] = {}
    for w in words:
        if len(w) < 4:
            continue
        pre = w[:2]
        suf = w[-2:]
        data.setdefault(pre, set()).add(suf)

    rows = [{"prefix": p, "distinct_suffixes": len(s), "suffixes": " ".join(sorted(s)[:8])}
            for p, s in data.items() if len(s) >= 3]
    return pd.DataFrame(rows).sort_values("distinct_suffixes", ascending=False).head(15)


def section_vocabulary_overlap(stats: pd.DataFrame) -> pd.DataFrame:
    """What fraction of each section's vocabulary is unique to that section?"""
    section_words: dict[str, set] = {}
    for word, row in stats.iterrows():
        for sec in str(row["sections_seen"]).split("|"):
            section_words.setdefault(sec, set()).add(word)

    rows = []
    for sec, words_set in section_words.items():
        unique = sum(
            1 for w in words_set
            if all(sec not in str(stats.loc[w, "sections_seen"]).split("|")
                   or str(stats.loc[w, "sections_seen"]) == sec
                   for _ in [None])
        )
        unique = sum(
            1 for w in words_set
            if len(str(stats.loc[w, "sections_seen"]).split("|")) == 1
        )
        rows.append({
            "section":         sec,
            "vocab_size":      len(words_set),
            "section_unique":  unique,
            "pct_unique":      round(100 * unique / len(words_set), 1),
        })
    return pd.DataFrame(rows).sort_values("vocab_size", ascending=False)


def main():
    print("Loading embeddings…")
    words, normed, stats = load()
    print(f"  {len(words)} words in vocabulary\n")

    print("=" * 60)
    print("TOP 2-CHAR PREFIXES  (by total token frequency)")
    print("=" * 60)
    df = ngram_analysis(words, stats, normed, n=2, side="prefix")
    df["coherence"] = df["coherence"].map(lambda x: f"{x:.3f}" if not pd.isna(x) else "n/a")
    print(df[["pattern","word_count","total_freq","dom_section","coherence","examples"]]
          .to_string(index=False))

    print()
    print("=" * 60)
    print("TOP 3-CHAR SUFFIXES  (by total token frequency)")
    print("=" * 60)
    df = ngram_analysis(words, stats, normed, n=3, side="suffix")
    df["coherence"] = df["coherence"].map(lambda x: f"{x:.3f}" if not pd.isna(x) else "n/a")
    print(df[["pattern","word_count","total_freq","dom_section","coherence","examples"]]
          .to_string(index=False))

    print()
    print("=" * 60)
    print("PREFIX → SUFFIX DIVERSITY  (2-char prefix, distinct 2-char suffixes)")
    print("=" * 60)
    print(suffix_diversity(words, stats).to_string(index=False))

    print()
    print("=" * 60)
    print("SECTION VOCABULARY OVERLAP")
    print("=" * 60)
    print(section_vocabulary_overlap(stats).to_string(index=False))


if __name__ == "__main__":
    main()
