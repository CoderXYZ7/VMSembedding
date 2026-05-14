"""
Train word2vec skip-gram on Voynich sentences and export embeddings + word stats.

Inputs:  data/sentences.json, data/metadata.csv
Outputs: data/vocab.json, data/embeddings.npy, data/word_stats.csv, data/w2v.model
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict, Counter
from gensim.models import Word2Vec

DATA = Path("data")

W2V_PARAMS = dict(
    vector_size=64,
    window=5,
    min_count=3,
    sg=1,
    epochs=50,
    seed=42,
    workers=4,
)


def load_sentences():
    with open(DATA / "sentences.json") as f:
        return json.load(f)


def build_word_stats(vocab: dict[str, int]) -> pd.DataFrame:
    meta = pd.read_csv(DATA / "metadata.csv")
    meta = meta[meta["word"].isin(vocab)]

    freq = meta.groupby("word").size().rename("frequency")

    max_folio = meta["folio_idx"].max() or 1.0
    mean_pos = (
        meta.groupby("word")["folio_idx"]
        .mean()
        .rename("mean_folio_position")
        .div(max_folio)
    )

    primary_section = (
        meta.groupby(["word", "section"])
        .size()
        .reset_index(name="cnt")
        .sort_values("cnt", ascending=False)
        .drop_duplicates("word")
        .set_index("word")["section"]
        .rename("primary_section")
    )

    sections_seen = (
        meta.groupby("word")["section"]
        .apply(lambda x: "|".join(sorted(x.unique())))
        .rename("sections_seen")
    )

    primary_language = (
        meta.groupby(["word", "language"])
        .size()
        .reset_index(name="cnt")
        .sort_values("cnt", ascending=False)
        .drop_duplicates("word")
        .set_index("word")["language"]
        .rename("primary_language")
    )

    line_len = meta.groupby("line_idx")["token_idx"].max().rename("line_len")
    meta2 = meta.join(line_len, on="line_idx")
    meta2["line_position"] = meta2.apply(
        lambda r: "initial" if r["token_idx"] == 0
        else ("final" if r["token_idx"] == r["line_len"] else "medial"), axis=1
    )
    dominant_position = (
        meta2.groupby(["word", "line_position"])
        .size()
        .reset_index(name="cnt")
        .sort_values("cnt", ascending=False)
        .drop_duplicates("word")
        .set_index("word")["line_position"]
        .rename("dominant_position")
    )
    initial_fraction = (
        meta2.groupby("word")
        .apply(lambda g: (g["line_position"] == "initial").sum() / len(g))
        .rename("initial_fraction")
    )

    # context / next / prev entropy: Shannon entropy of co-occurrence distributions
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    ctx:  dict[str, Counter] = defaultdict(Counter)
    nxt:  dict[str, Counter] = defaultdict(Counter)  # next-word distribution
    prv:  dict[str, Counter] = defaultdict(Counter)  # prev-word distribution
    for sent in sents:
        for i, w in enumerate(sent):
            for j in range(max(0, i - 5), min(len(sent), i + 6)):
                if j != i:
                    ctx[w][sent[j]] += 1
            if i + 1 < len(sent):
                nxt[w][sent[i + 1]] += 1
            if i > 0:
                prv[w][sent[i - 1]] += 1

    def _entropy(c: Counter) -> float:
        total = sum(c.values())
        if total == 0:
            return 0.0
        p = np.array(list(c.values())) / total
        return float(-np.sum(p * np.log2(p + 1e-12)))

    context_entropy = pd.Series(
        {w: _entropy(ctx[w]) for w in vocab}, name="context_entropy"
    )
    context_diversity = pd.Series(
        {w: len(ctx[w]) for w in vocab}, name="context_diversity"
    )
    next_entropy = pd.Series(
        {w: _entropy(nxt[w]) for w in vocab}, name="next_entropy"
    )
    prev_entropy = pd.Series(
        {w: _entropy(prv[w]) for w in vocab}, name="prev_entropy"
    )

    stats = pd.concat([freq, primary_section, sections_seen, mean_pos,
                       primary_language, dominant_position, initial_fraction,
                       context_entropy, context_diversity,
                       next_entropy, prev_entropy], axis=1)
    stats.index.name = "word"
    stats = stats.reset_index()
    stats["index"] = stats["word"].map(vocab)
    stats = stats[["word", "index", "frequency", "primary_section", "sections_seen",
                   "mean_folio_position", "primary_language",
                   "dominant_position", "initial_fraction",
                   "context_entropy", "context_diversity",
                   "next_entropy", "prev_entropy"]]
    return stats.sort_values("index").reset_index(drop=True)


def main():
    sentences = load_sentences()
    print(f"Training word2vec on {len(sentences):,} sentences…")

    model = Word2Vec(sentences, **W2V_PARAMS)

    words = sorted(model.wv.key_to_index.keys(),
                   key=lambda w: -model.wv.get_vecattr(w, "count"))
    vocab = {w: i for i, w in enumerate(words)}

    vectors = np.array([model.wv[w] for w in words], dtype=np.float32)

    vocab_path = DATA / "vocab.json"
    with open(vocab_path, "w") as f:
        json.dump(vocab, f)
    print(f"  {len(vocab):,} words in vocabulary → {vocab_path}")

    emb_path = DATA / "embeddings.npy"
    np.save(emb_path, vectors)
    print(f"  Embeddings shape {vectors.shape} → {emb_path}")

    model_path = DATA / "w2v.model"
    model.save(str(model_path))
    print(f"  Model saved → {model_path}")

    stats = build_word_stats(vocab)
    stats_path = DATA / "word_stats.csv"
    stats.to_csv(stats_path, index=False)
    print(f"  Word stats → {stats_path}")

    top = stats.nlargest(10, "frequency")[["word", "frequency", "primary_section"]]
    print("\nTop 10 most frequent words:")
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
