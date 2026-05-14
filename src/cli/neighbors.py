"""
Nearest-neighbor explorer for Voynich word embeddings.

Usage:
  python3 neighbors.py daiin              # top-10 neighbors of 'daiin'
  python3 neighbors.py daiin chol 15      # top-15 neighbors of both words
  python3 neighbors.py --cluster 8        # show 8 vocabulary clusters (KMeans)
  python3 neighbors.py --analogy A B C    # vector analogy: A - B + C = ?
  python3 neighbors.py --interpolate A B  # semantic path from A to B (10 steps)
  python3 neighbors.py --interpolate A B 20  # same, 20 steps
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    embeddings = np.load(DATA / "embeddings.npy")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = embeddings / norms
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    return words, normed, stats


def nearest(query_word: str, words: list, normed: np.ndarray,
            stats: pd.DataFrame, top_n: int = 10):
    if query_word not in words:
        print(f"  '{query_word}' not in vocabulary")
        return
    idx = words.index(query_word)
    sims = normed @ normed[idx]
    ranked = np.argsort(-sims)
    print(f"\nNearest neighbors of '{query_word}':")
    print(f"  {'word':<20} {'similarity':>10}  {'freq':>6}  section")
    print(f"  {'-'*20} {'-'*10}  {'-'*6}  -------")
    shown = 0
    for i in ranked:
        if words[i] == query_word:
            continue
        w = words[i]
        sim = sims[i]
        row = stats.loc[w] if w in stats.index else None
        freq = int(row["frequency"]) if row is not None else "?"
        sec = row["primary_section"] if row is not None else "?"
        print(f"  {w:<20} {sim:>10.4f}  {freq:>6}  {sec}")
        shown += 1
        if shown >= top_n:
            break


def cluster(words: list, normed: np.ndarray, stats: pd.DataFrame, k: int = 8):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(normed)

    print(f"\n{k}-cluster KMeans partition of vocabulary ({len(words)} words):\n")
    for c in range(k):
        mask = labels == c
        cluster_words = [words[i] for i in range(len(words)) if mask[i]]
        freqs = {w: int(stats.loc[w, "frequency"]) if w in stats.index else 0
                 for w in cluster_words}
        top = sorted(cluster_words, key=lambda w: -freqs[w])[:12]
        sections = [stats.loc[w, "primary_section"] if w in stats.index else "?"
                    for w in cluster_words]
        from collections import Counter
        dominant_sec = Counter(sections).most_common(1)[0][0]
        print(f"  Cluster {c+1:>2} ({sum(mask):>4} words, dom. section: {dominant_sec})")
        print(f"    {' · '.join(top)}")
        print()


def interpolate(word_a: str, word_b: str, words: list, normed: np.ndarray,
               stats: pd.DataFrame, steps: int = 10):
    """Trace the semantic path between two words in embedding space."""
    for w in [word_a, word_b]:
        if w not in words:
            print(f"  '{w}' not in vocabulary")
            return
    ia, ib = words.index(word_a), words.index(word_b)
    va, vb = normed[ia], normed[ib]
    cos_dist = float(1.0 - np.dot(va, vb))
    print(f"\nSemantic path: '{word_a}' → '{word_b}'  "
          f"(cosine dist={cos_dist:.4f}, {steps} steps)\n")
    print(f"  {'step':>5}  {'t':>5}  {'nearest word':<20}  {'sim':>8}  section")
    print(f"  {'-----':>5}  {'---':>5}  {'-'*20}  {'--------':>8}  -------")
    seen: set[str] = set()
    for step in range(steps + 1):
        t = step / steps
        # slerp between va and vb
        omega = np.arccos(np.clip(np.dot(va, vb), -1.0, 1.0))
        if abs(omega) < 1e-8:
            point = va
        else:
            point = (np.sin((1 - t) * omega) * va + np.sin(t * omega) * vb) / np.sin(omega)
        point = point / (np.linalg.norm(point) + 1e-12)
        sims = normed @ point
        ranked = np.argsort(-sims)
        # find nearest word not yet shown (to avoid repetition at endpoints)
        for i in ranked:
            w = words[i]
            if w not in seen or step == 0 or step == steps:
                nearest_w = w
                nearest_sim = float(sims[i])
                break
        seen.add(nearest_w)
        row = stats.loc[nearest_w] if nearest_w in stats.index else None
        sec  = row["primary_section"] if row is not None else "?"
        print(f"  {step:>5}  {t:>5.2f}  {nearest_w:<20}  {nearest_sim:>8.4f}  {sec}")


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return

    words, normed, stats = load()

    if args[0] == "--interpolate":
        if len(args) < 3:
            print("Usage: --interpolate A B [steps]")
            return
        a, b = args[1], args[2]
        steps = int(args[3]) if len(args) > 3 else 10
        interpolate(a, b, words, normed, stats, steps)
        return

    if args[0] == "--cluster":
        k = int(args[1]) if len(args) > 1 else 8
        cluster(words, normed, stats, k)
        return

    if args[0] == "--analogy":
        if len(args) < 4:
            print("Usage: --analogy A B C  (computes A - B + C = ?)")
            return
        a, b, c = args[1], args[2], args[3]
        top_n = int(args[4]) if len(args) > 4 else 10
        missing = [w for w in [a, b, c] if w not in words]
        if missing:
            print(f"Not in vocabulary: {', '.join(missing)}")
            return
        ia, ib, ic = words.index(a), words.index(b), words.index(c)
        query = normed[ia] - normed[ib] + normed[ic]
        norm = np.linalg.norm(query)
        if norm == 0:
            print("Zero vector result.")
            return
        query = query / norm
        sims = normed @ query
        ranked = np.argsort(-sims)
        exclude = {a, b, c}
        print(f"\n{a} − {b} + {c} = ?")
        print(f"  {'word':<20} {'similarity':>10}  {'freq':>6}  section")
        print(f"  {'-'*20} {'-'*10}  {'-'*6}  -------")
        shown = 0
        for i in ranked:
            w = words[i]
            if w in exclude:
                continue
            row = stats.loc[w] if w in stats.index else None
            freq = int(row["frequency"]) if row is not None else "?"
            sec = row["primary_section"] if row is not None else "?"
            print(f"  {w:<20} {sims[i]:>10.4f}  {freq:>6}  {sec}")
            shown += 1
            if shown >= top_n:
                break
        return

    top_n = 10
    query_words = []
    for a in args:
        if a.isdigit():
            top_n = int(a)
        else:
            query_words.append(a)

    for w in query_words:
        nearest(w, words, normed, stats, top_n)


if __name__ == "__main__":
    main()
