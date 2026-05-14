"""
Unsupervised Hidden Markov Model over Voynich word sequences.

Treats each word token as an observation drawn from a discrete HMM with K
latent states.  The states correspond to unobserved functional categories
(analogous to part-of-speech tags) inferred purely from sequential
word-order statistics.

Method: Baum-Welch EM (hmmlearn BernoulliHMM → CategoricalHMM).
  - Each word type → integer ID (vocabulary index)
  - Each sentence is one observation sequence
  - Multiple restarts pick the run with highest log-likelihood

Outputs:
  - Console: per-state most probable words + section distribution
  - data/hmm_states.csv — word, hmm_state, state_prob
  - hmm_states.html — scatter of UMAP coordinates coloured by HMM state

Usage:  python3 hidden_markov.py [--states K]   (default K=6)
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")


def load(min_count: int = 3):
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    # Build vocabulary from words seen ≥ min_count times
    from collections import Counter
    freq: Counter = Counter(w for s in sents for w in s)
    vocab = {w: i for i, (w, _) in
             enumerate(sorted(((w, c) for w, c in freq.items() if c >= min_count),
                              key=lambda x: -x[1]))}
    unk_id = len(vocab)  # OOV sentinel
    return sents, vocab, unk_id


def encode_sequences(sents: list, vocab: dict, unk_id: int):
    """Convert word sequences to integer sequences; filter very short lines."""
    seqs = []
    for sent in sents:
        ids = [vocab.get(w, unk_id) for w in sent]
        if len(ids) >= 2:
            seqs.append(np.array(ids, dtype=np.int32))
    return seqs


def fit_hmm(seqs: list, n_states: int, n_obs: int, n_restarts: int = 5):
    try:
        from hmmlearn.hmm import CategoricalHMM
    except ImportError:
        raise SystemExit(
            "hmmlearn not installed — run: pip install hmmlearn --break-system-packages"
        )

    X    = np.concatenate([s.reshape(-1, 1) for s in seqs])
    lens = [len(s) for s in seqs]

    best_model, best_score = None, -np.inf
    rng = np.random.default_rng(42)
    for restart in range(n_restarts):
        model = CategoricalHMM(
            n_components=n_states,
            n_iter=200,
            tol=1e-4,
            random_state=int(rng.integers(0, 2**31)),
            init_params="ste",
            params="ste",
        )
        model.n_features = n_obs + 1   # +1 for OOV
        try:
            model.fit(X, lens)
            score = model.score(X, lens)
            print(f"  restart {restart+1}/{n_restarts}  log-lik={score:.1f}")
            if score > best_score:
                best_score = score
                best_model = model
        except Exception as e:
            print(f"  restart {restart+1} failed: {e}")

    return best_model, best_score


def viterbi_states(model, seqs: list) -> list[np.ndarray]:
    from hmmlearn.hmm import CategoricalHMM
    state_seqs = []
    for s in seqs:
        _, states = model.decode(s.reshape(-1, 1))
        state_seqs.append(states)
    return state_seqs


def analyse(model, vocab: dict, seqs: list, state_seqs: list,
            stats: pd.DataFrame, n_top: int = 12):
    id_to_word = {i: w for w, i in vocab.items()}
    n_states   = model.n_components
    emit       = model.emissionprob_         # shape (n_states, n_obs+1)

    sec_map = stats["primary_section"].to_dict()

    print(f"\nHMM results — {n_states} latent states\n")
    state_rows = []
    for s in range(n_states):
        # top emitted words
        top_ids = np.argsort(-emit[s])[:n_top]
        top_words = [(id_to_word.get(i, "<OOV>"), float(emit[s, i])) for i in top_ids
                     if i in id_to_word]
        # collect tokens assigned to this state
        state_tokens = [id_to_word[seqs[si][ti]]
                        for si, st in enumerate(state_seqs)
                        for ti, sv in enumerate(st)
                        if sv == s and seqs[si][ti] in id_to_word]
        from collections import Counter
        sec_counts = Counter(sec_map.get(w, "?") for w in state_tokens)
        dom_sec = sec_counts.most_common(1)[0][0] if sec_counts else "?"
        top5 = " ".join(f"{w}({p:.3f})" for w, p in top_words[:5])
        print(f"  State {s}  (dominant={dom_sec}, n_tokens={len(state_tokens):,})")
        print(f"    Top: {top5}")
        for w, p in top_words:
            state_rows.append({
                "word":       w,
                "hmm_state":  s,
                "emit_prob":  round(p, 6),
                "dom_section": dom_sec,
            })
    return pd.DataFrame(state_rows)


def build_figure(state_df: pd.DataFrame, n_states: int) -> "go.Figure | None":
    import plotly.graph_objects as go
    import plotly.offline as offline

    umap_path = DATA / "embeddings_2d.npy"
    vocab_path = DATA / "vocab.json"
    if not umap_path.exists() or not vocab_path.exists():
        return None

    with open(vocab_path) as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    coords = np.load(umap_path)

    # build lookup: word → best HMM state (highest emit prob)
    best_state = (
        state_df.sort_values("emit_prob", ascending=False)
        .drop_duplicates("word")
        .set_index("word")["hmm_state"]
        .to_dict()
    )

    PALETTE = [
        "#e53935", "#8e24aa", "#1e88e5", "#00897b",
        "#fb8c00", "#6d4c41", "#26c6da", "#43a047",
    ]

    fig = go.Figure()
    for s in range(n_states):
        color = PALETTE[s % len(PALETTE)]
        indices = [i for i, w in enumerate(words_ordered) if best_state.get(w, -1) == s]
        if not indices:
            continue
        xs = coords[indices, 0]
        ys = coords[indices, 1]
        ws = [words_ordered[i] for i in indices]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers+text",
            name=f"State {s}",
            marker=dict(color=color, size=7, opacity=0.75,
                        line=dict(width=0.5, color="white")),
            text=ws,
            textfont=dict(size=7, color="rgba(30,30,30,0.45)"),
            textposition="top center",
            hovertemplate="<b>%{text}</b><br>HMM state=%{name}<extra></extra>",
        ))

    fig.update_layout(
        title=f"Voynich UMAP — words coloured by HMM latent state ({n_states} states)",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        plot_bgcolor="white", paper_bgcolor="white",
        width=1100, height=800,
        margin=dict(l=10, r=10, t=70, b=10),
    )
    return fig


def main():
    n_states = 6
    for i, a in enumerate(sys.argv[1:]):
        if a == "--states" and i + 2 <= len(sys.argv) - 1:
            n_states = int(sys.argv[i + 2])

    print(f"Loading corpus (min_count=3)…")
    sents, vocab, unk_id = load(min_count=3)
    n_obs = len(vocab)
    print(f"  {len(sents):,} sentences, {n_obs} word types")

    seqs = encode_sequences(sents, vocab, unk_id)
    print(f"  {len(seqs):,} encoded sequences (≥2 tokens)")

    print(f"\nFitting HMM with {n_states} states (5 random restarts)…")
    model, score = fit_hmm(seqs, n_states, n_obs)
    if model is None:
        print("All restarts failed.")
        return
    print(f"\nBest log-likelihood: {score:.2f}")

    print("Running Viterbi decoding…")
    state_seqs = viterbi_states(model, seqs)

    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    state_df = analyse(model, vocab, seqs, state_seqs, stats)

    out_csv = DATA / "hmm_states.csv"
    state_df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(state_df):,} rows → {out_csv}")

    fig = build_figure(state_df, n_states)
    if fig is not None:
        import plotly.offline as offline
        out_html = "hmm_states.html"
        offline.plot(fig, filename=out_html, auto_open=False)
        print(f"Saved → {out_html}")
    else:
        print("UMAP coordinates not found; skipping scatter plot.")


if __name__ == "__main__":
    main()
