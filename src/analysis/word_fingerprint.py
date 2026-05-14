"""
Multi-dimensional word fingerprint for any Voynich word.

Aggregates all available signals — embedding neighbors, morphological
family, HMM state, context entropy, positional behaviour, PMI collocates,
and character composition — into a single-page HTML fingerprint card.

Usage:  python3 word_fingerprint.py <word> [word2 ...]
        python3 word_fingerprint.py daiin chedy ol
Output: word_fingerprint_<word>.html for each word
"""

import sys
import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")


def load_all():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}

    emb = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = emb / norms

    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")

    fam_map: dict = {}
    fam_path = DATA / "word_families.csv"
    if fam_path.exists():
        fam_df = pd.read_csv(fam_path).set_index("word")
        fam_map = fam_df["family_core"].to_dict()

    hmm_map: dict = {}
    hmm_path = DATA / "hmm_states.csv"
    if hmm_path.exists():
        hmm_df = pd.read_csv(hmm_path)
        best = (hmm_df.sort_values("emit_prob", ascending=False)
                .drop_duplicates("word").set_index("word")["hmm_state"])
        hmm_map = best.to_dict()

    pmi_df = None
    pmi_path = DATA / "pmi.csv"
    if pmi_path.exists():
        pmi_df = pd.read_csv(pmi_path)

    comm_map: dict = {}
    comm_path = DATA / "word_communities.csv"
    if comm_path.exists():
        comm_df = pd.read_csv(comm_path).set_index("word")
        comm_map = comm_df["community_id"].to_dict()

    morph_map: dict[str, list] = {}
    morph_path = DATA / "morpheme_candidates.csv"
    if morph_path.exists():
        morph_df = pd.read_csv(morph_path)
        for _, row in morph_df.iterrows():
            morph_map[row["morpheme"]] = row["example_words"].split(", ")

    coords_2d = np.load(DATA / "embeddings_2d.npy")

    return (words_ordered, word_idx, normed, stats, fam_map,
            hmm_map, pmi_df, comm_map, morph_map, coords_2d)


def top_neighbors(word: str, word_idx: dict, normed: np.ndarray,
                  words: list, n: int = 12) -> list[dict]:
    if word not in word_idx:
        return []
    idx = word_idx[word]
    sims = normed @ normed[idx]
    ranked = np.argsort(-sims)
    results = []
    for i in ranked:
        if words[i] == word:
            continue
        results.append({"word": words[i], "sim": float(sims[i])})
        if len(results) >= n:
            break
    return results


def top_pmi(word: str, pmi_df: pd.DataFrame, n: int = 8) -> list[dict]:
    if pmi_df is None:
        return []
    mask = (pmi_df["w1"] == word) | (pmi_df["w2"] == word)
    sub = pmi_df[mask].nlargest(n, "npmi")
    results = []
    for _, row in sub.iterrows():
        partner = row["w2"] if row["w1"] == word else row["w1"]
        results.append({"partner": partner, "npmi": float(row["npmi"]),
                        "count": int(row["count"])})
    return results


def char_composition(word: str) -> dict:
    vowels = set("aeiou")
    semivowels = set("yh")
    n = len(word)
    if n == 0:
        return {}
    return {
        "length": n,
        "vowel_frac":     sum(c in vowels for c in word) / n,
        "semivowel_frac": sum(c in semivowels for c in word) / n,
        "consonant_frac": sum(c not in vowels | semivowels for c in word) / n,
    }


def morph_segments(word: str, morph_map: dict) -> list[str]:
    """Find which morpheme candidates this word contains."""
    return [m for m, examples in morph_map.items() if word in examples]


def build_fingerprint(word: str, data: tuple) -> go.Figure | None:
    (words_ordered, word_idx, normed, stats, fam_map,
     hmm_map, pmi_df, comm_map, morph_map, coords_2d) = data

    if word not in word_idx:
        print(f"  '{word}' not in vocabulary (min_count=3)")
        return None

    row = stats.loc[word] if word in stats.index else None
    neighbors = top_neighbors(word, word_idx, normed, words_ordered)
    pmi_hits  = top_pmi(word, pmi_df)
    comp      = char_composition(word)
    morphemes = morph_segments(word, morph_map)

    freq     = int(row["frequency"])          if row is not None else 0
    section  = row["primary_section"]         if row is not None else "?"
    h_ctx    = float(row["context_entropy"])  if row is not None else 0.0
    h_next   = float(row["next_entropy"])     if row is not None else 0.0
    h_prev   = float(row["prev_entropy"])     if row is not None else 0.0
    init_frac = float(row["initial_fraction"]) if row is not None else 0.0
    folio_pos = float(row["mean_folio_position"]) if row is not None else 0.5
    hmm_state = hmm_map.get(word, -1)
    fam_core  = fam_map.get(word, "")
    community = comm_map.get(word, -1)

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Nearest neighbours (cosine sim)",
            "Context entropy profile",
            "Char composition",
            "UMAP position (word highlighted)",
            "PMI collocates",
            "Word properties",
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.10,
        specs=[[{"type": "xy"}, {"type": "xy"}, {"type": "domain"}],
               [{"type": "xy"}, {"type": "xy"}, {"type": "table"}]],
    )

    # ── neighbours bar ─────────────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=[n["sim"] for n in neighbors],
        y=[n["word"] for n in neighbors],
        orientation="h",
        marker_color="#1565c0",
        hovertemplate="%{y}: sim=%{x:.4f}<extra></extra>",
        showlegend=False,
    ), row=1, col=1)

    # ── entropy profile ────────────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=["ctx entropy", "next entropy", "prev entropy"],
        y=[h_ctx, h_next, h_prev],
        marker_color=["#e53935", "#fb8c00", "#43a047"],
        hovertemplate="%{x}: %{y:.3f} bits<extra></extra>",
        showlegend=False,
    ), row=1, col=2)

    # ── char composition pie ───────────────────────────────────────────────
    fig.add_trace(go.Pie(
        labels=["vowels", "semi-vowels (y/h)", "consonants"],
        values=[comp.get("vowel_frac", 0),
                comp.get("semivowel_frac", 0),
                comp.get("consonant_frac", 0)],
        marker_colors=["#43a047", "#fb8c00", "#1e88e5"],
        textinfo="label+percent",
        hovertemplate="%{label}: %{percent}<extra></extra>",
    ), row=1, col=3)

    # ── UMAP scatter (all words grey, target red) ──────────────────────────
    fig.add_trace(go.Scatter(
        x=coords_2d[:, 0], y=coords_2d[:, 1],
        mode="markers",
        marker=dict(color="#e0e0e0", size=3, opacity=0.5),
        hoverinfo="skip", showlegend=False,
    ), row=2, col=1)
    idx = word_idx[word]
    fig.add_trace(go.Scatter(
        x=[coords_2d[idx, 0]], y=[coords_2d[idx, 1]],
        mode="markers+text",
        text=[word],
        textfont=dict(size=11, color="#c62828"),
        textposition="top center",
        marker=dict(color="#c62828", size=14,
                    line=dict(width=2, color="white")),
        hovertemplate=f"{word}<extra></extra>",
        showlegend=False,
    ), row=2, col=1)

    # ── PMI collocates ─────────────────────────────────────────────────────
    if pmi_hits:
        fig.add_trace(go.Bar(
            x=[p["npmi"] for p in pmi_hits],
            y=[p["partner"] for p in pmi_hits],
            orientation="h",
            marker_color="#00897b",
            hovertemplate="%{y}: NPMI=%{x:.3f}<extra></extra>",
            showlegend=False,
        ), row=2, col=2)
    else:
        fig.add_trace(go.Scatter(
            x=[0], y=[0], mode="text",
            text=["no PMI data"],
            textfont=dict(color="#aaa"),
            showlegend=False,
        ), row=2, col=2)

    # ── properties table ───────────────────────────────────────────────────
    prop_keys = [
        "Word", "Frequency", "Section", "Folio position",
        "Initial fraction", "HMM state", "Community",
        "Family core", "Morphemes", "Length",
    ]
    prop_vals = [
        word, str(freq), section, f"{folio_pos:.3f}",
        f"{init_frac:.1%}",
        str(hmm_state) if hmm_state >= 0 else "—",
        str(int(community)) if community >= 0 else "—",
        fam_core if fam_core else "—",
        ", ".join(morphemes[:6]) if morphemes else "—",
        str(comp.get("length", len(word))),
    ]
    fig.add_trace(go.Table(
        header=dict(values=["Property", "Value"],
                    fill_color="#263238", font_color="white",
                    align="left"),
        cells=dict(values=[prop_keys, prop_vals],
                   fill_color=[["#f5f5f5", "#fff"] * 6],
                   align="left", font_size=12),
    ), row=2, col=3)

    fig.update_layout(
        title=f"Word fingerprint: <b>{word}</b>  "
              f"[freq={freq}, section={section}, HMM={hmm_state}]",
        width=1300, height=860,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=40),
        showlegend=False,
    )
    fig.update_xaxes(range=[0, 1], row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=2, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=2, col=1)
    return fig


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 word_fingerprint.py <word> [word2 ...]")
        print("Example: python3 word_fingerprint.py daiin chedy ol")
        return

    words_to_show = sys.argv[1:]
    print("Loading data…")
    data = load_all()

    for word in words_to_show:
        print(f"Building fingerprint for '{word}'…")
        fig = build_fingerprint(word, data)
        if fig is None:
            continue
        out = f"word_fingerprint_{word}.html"
        offline.plot(fig, filename=out, auto_open=False)
        print(f"  Saved → {out}")


if __name__ == "__main__":
    main()
