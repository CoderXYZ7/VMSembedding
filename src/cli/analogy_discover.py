"""
Morphologically-guided analogy discovery for Voynich word embeddings.

Tests whether known EVA morphological transformations produce consistent
offset vectors in embedding space.  For each transformation type:
  - Finds all word pairs (A, B) that differ only by the transformation
  - Computes the cosine similarity between all pairwise offset vectors
  - High mean cosine similarity = the transformation has a consistent
    embedding representation → likely a real morphological unit

Transformations tested:
  Prefix additions/substitutions:
    qo- prefix:    keedy ↔ qokeedy
    ol- prefix:    chedy ↔ olchedy
    ch-/sh-:       chedy ↔ shedy
    d-  addition:  aiin  ↔ daiin
    y-  addition:  aiin  ↔ yaiin
    o-  addition:  chedy ↔ ochedy
    s-  addition:  aiin  ↔ saiin, chedy ↔ schedy
  Suffix changes:
    -y → -dy:      che  ↔ chedy  (if both in vocab)
    -ain → -aiin:  okain ↔ okaiin
    -edy → -eedy:  qokedy ↔ qokeedy
    -ey → -eey:    okeey ↔ okeeey

Usage:  python3 analogy_discover.py
Output: data/analogies.csv, console summary
"""

import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path("data")

TRANSFORMS = [
    # (name, regex_a, regex_b, template_b)
    ("qo- prefix",     r"^(?!qo)(.+)$",         None,   lambda m: "qo" + m.group(1)),
    ("ol- prefix",     r"^(?!ol)(.+)$",          None,   lambda m: "ol" + m.group(1)),
    ("l- prefix",      r"^(?!l)([^l].+)$",       None,   lambda m: "l"  + m.group(1)),
    ("d- prefix",      r"^(?!d)([^qocsylatd].+)$", None, lambda m: "d"  + m.group(1)),
    ("o- prefix",      r"^(?!o)([^qo].+)$",      None,   lambda m: "o"  + m.group(1)),
    ("y- prefix",      r"^(?!y)([^qocslatdy].+)$", None, lambda m: "y"  + m.group(1)),
    ("s- prefix",      r"^(?!s)([^qoclaty].+)$", None,   lambda m: "s"  + m.group(1)),
    ("ch→sh subst.",   r"^ch(.+)$",              None,   lambda m: "sh" + m.group(1)),
    ("sh→ch subst.",   r"^sh(.+)$",              None,   lambda m: "ch" + m.group(1)),
    ("-ain→-aiin sfx", r"^(.+)ain$",             None,   lambda m: m.group(1) + "aiin"),
    ("-edy→-eedy sfx", r"^(.+)edy$",             None,   lambda m: m.group(1) + "eedy"),
    ("-ey→-eey sfx",   r"^(.+[^e])ey$",          None,   lambda m: m.group(1) + "eey"),
    ("-y drop",        r"^(.{3,})y$",             None,   lambda m: m.group(1)),
    ("-dy→-y sfx",     r"^(.+)dy$",              None,   lambda m: m.group(1) + "y"),
    ("qo-→o- subst.",  r"^qo(.+)$",              None,   lambda m: "o"  + m.group(1)),
]


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    emb   = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = emb / norms

    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    return vocab, words_ordered, normed, stats


def offset_coherence(pairs: list[tuple[int, int]],
                     normed: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean pairwise cosine similarity of unit offset vectors."""
    if len(pairs) < 2:
        return 0.0, np.zeros(normed.shape[1])
    offsets = np.array([normed[i] - normed[j] for i, j in pairs], dtype=np.float32)
    nms = np.linalg.norm(offsets, axis=1, keepdims=True)
    nms[nms == 0] = 1.0
    offsets /= nms
    sim = cosine_similarity(offsets)
    np.fill_diagonal(sim, 0)
    n = len(pairs)
    mean_sim = float(sim.sum() / (n * (n - 1))) if n > 1 else 0.0
    centroid = offsets.mean(axis=0)
    return mean_sim, centroid


def main():
    print("Loading embeddings…")
    vocab, words, normed, stats = load()

    ft_path = DATA / "embeddings_ft.npy"
    normed_ft = None
    if ft_path.exists():
        ft = np.load(ft_path).astype(np.float32)
        ft_norms = np.linalg.norm(ft, axis=1, keepdims=True)
        ft_norms[ft_norms == 0] = 1.0
        normed_ft = ft / ft_norms
    word_set = set(vocab.keys())

    results = []
    for name, pattern, _, transform in TRANSFORMS:
        pairs   = []    # (idx_A, idx_B)  offset = normed[A] - normed[B]
        pair_words = []
        for w in words:
            m = re.match(pattern, w)
            if not m:
                continue
            w2 = transform(m)
            if w2 == w or w2 not in word_set:
                continue
            pairs.append((vocab[w], vocab[w2]))
            pair_words.append((w, w2))

        if len(pairs) < 2:
            continue

        coh, centroid    = offset_coherence(pairs, normed)
        coh_ft, _        = offset_coherence(pairs, normed_ft) if normed_ft is not None else (float("nan"), None)

        # sort by sum of frequencies for display
        pair_with_freq = []
        for (w1, w2), (i, j) in zip(pair_words, pairs):
            f1 = int(stats.loc[w1, "frequency"]) if w1 in stats.index else 0
            f2 = int(stats.loc[w2, "frequency"]) if w2 in stats.index else 0
            pair_with_freq.append((f1 + f2, w1, w2))
        pair_with_freq.sort(reverse=True)

        results.append({
            "transform":  name,
            "n_pairs":    len(pairs),
            "coherence":  round(coh, 4),
            "coh_ft":     round(coh_ft, 4) if not np.isnan(coh_ft) else float("nan"),
            "top_pairs":  [(w1, w2) for _, w1, w2 in pair_with_freq[:8]],
        })
        for _, w1, w2 in pair_with_freq[:20]:
            pass  # consumed in results already

    results.sort(key=lambda r: -r["coherence"])

    print(f"\nMorphological transform coherence (w2v vs FastText offset vectors):")
    print(f"  {'transform':<22}  n    w2v     FT     top pairs")
    for r in results:
        pairs_str = "  ".join(f"{w1}→{w2}" for w1, w2 in r["top_pairs"][:4])
        ft_str = f"{r['coh_ft']:.4f}" if not np.isnan(r["coh_ft"]) else "  n/a "
        print(f"  {r['transform']:<22}  {r['n_pairs']:3d}  {r['coherence']:.4f}  {ft_str}  "
              f"({pairs_str})")

    # save CSV
    rows = []
    for r in results:
        for rank, (w1, w2) in enumerate(r["top_pairs"]):
            rows.append({
                "transform":  r["transform"],
                "n_pairs":    r["n_pairs"],
                "coherence":  r["coherence"],
                "coherence_ft": r["coh_ft"],
                "word_a": w1, "word_b": w2,
                "pair_rank": rank + 1,
            })
    df = pd.DataFrame(rows)
    out = DATA / "analogies.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df)} rows → {out}")


if __name__ == "__main__":
    main()
