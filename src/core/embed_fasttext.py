"""
Train a FastText skip-gram model on Voynich sentences and export embeddings.

FastText uses character n-grams (min_n=2, max_n=5) so morphologically related
EVA words (daiin / aiin / cheaiin / saiin) share subword representations.
This produces better vectors for rare words and exposes morphological paradigms.

Inputs:  data/sentences.json, data/vocab.json
Outputs: data/embeddings_ft.npy       (FastText vectors for the word2vec vocab)
         data/ft.model                 (full FastText model)

Run reduce.py --ft afterwards to get data/embeddings_2d_ft.npy
"""

import json
import numpy as np
from pathlib import Path
from gensim.models import FastText

DATA = Path("data")

FT_PARAMS = dict(
    vector_size=64,
    window=5,
    min_count=2,          # lower than w2v: n-grams compensate for rarity
    sg=1,
    epochs=50,
    seed=42,
    workers=4,
    min_n=2,
    max_n=5,
)


def main():
    with open(DATA / "sentences.json") as f:
        sentences = json.load(f)
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)

    print(f"Training FastText on {len(sentences):,} sentences…")
    model = FastText(sentences, **FT_PARAMS)

    # Export vectors for every word in the word2vec vocab (same index order)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    vectors = np.array([model.wv[w] for w in words_ordered], dtype=np.float32)

    emb_path = DATA / "embeddings_ft.npy"
    np.save(emb_path, vectors)
    print(f"  FastText embeddings {vectors.shape} → {emb_path}")

    model_path = DATA / "ft.model"
    model.save(str(model_path))
    print(f"  FastText model → {model_path}")

    # Quick comparison: for the 10 most frequent words, compare top-5 neighbours
    # between FastText and word2vec
    w2v_path = DATA / "embeddings.npy"
    if w2v_path.exists():
        w2v = np.load(w2v_path).astype(np.float32)
        w2v_norms = np.linalg.norm(w2v, axis=1, keepdims=True)
        w2v_norms[w2v_norms == 0] = 1.0
        w2v_normed = w2v / w2v_norms

        ft_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        ft_norms[ft_norms == 0] = 1.0
        ft_normed = vectors / ft_norms

        print("\nTop-5 neighbours comparison (word2vec vs FastText):")
        for w in words_ordered[:10]:
            idx = vocab[w]
            w2v_sim = w2v_normed @ w2v_normed[idx]
            ft_sim  = ft_normed  @ ft_normed[idx]
            w2v_sim[idx] = -1
            ft_sim[idx]  = -1
            w2v_top = [words_ordered[i] for i in np.argsort(-w2v_sim)[:5]]
            ft_top  = [words_ordered[i] for i in np.argsort(-ft_sim)[:5]]
            print(f"\n  {w}")
            print(f"    w2v: {' | '.join(w2v_top)}")
            print(f"    ft : {' | '.join(ft_top)}")


if __name__ == "__main__":
    main()
