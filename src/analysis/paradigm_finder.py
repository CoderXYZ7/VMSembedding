"""
Morphological paradigm detection for the Voynich Manuscript.

Searches the vocabulary for groups of words that share a common stem but
differ in their prefix or suffix, then checks whether the embedding offsets
between members are consistent (analogical geometry).

Method:
  1. Stem clustering — group words by their first N and last N characters
     (stem = strip first/last 1–3 chars); require ≥3 members per group
  2. Affix inventory — extract the varying affix for each stem group
  3. Offset consistency — for each affix pair (A→B), compute the mean offset
     vector and measure its cosine consistency across all stem groups that
     contain both A and B
  4. Analogy accuracy — for each consistent offset, test A - affix_A + affix_B
     and see how often it retrieves a word in the B-form group (top-5 hits)

Reports the most consistent affixation patterns and which "inflectional
paradigms" are best supported by the embedding geometry.

Output: paradigm_finder.html   data/paradigm_offsets.csv
"""

import json
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")
MIN_STEM_GROUP = 3    # minimum words sharing a stem
MIN_PAIRS = 5         # minimum stem groups exhibiting an affix pair
TOP_N = 5             # analogy top-N for accuracy check
MAX_AFFIX_LEN = 4     # max characters in an affix


def load():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    word_idx = {w: i for i, w in enumerate(words_ordered)}
    emb = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = emb / norms
    return words_ordered, word_idx, normed


def build_stem_groups(words: list, min_len: int = 4,
                      affix_len_range: range = range(1, MAX_AFFIX_LEN + 1),
                      mode: str = "suffix") -> dict:
    """
    mode='suffix': stem = word[:-affix_len], affix = word[-affix_len:]
    mode='prefix': stem = word[affix_len:],  affix = word[:affix_len]
    """
    groups: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    for w in words:
        if len(w) < min_len:
            continue
        for afx_len in affix_len_range:
            if afx_len >= len(w):
                continue
            if mode == "suffix":
                stem  = w[:-afx_len]
                affix = w[-afx_len:]
            else:
                stem  = w[afx_len:]
                affix = w[:afx_len]
            if len(stem) < 2:
                continue
            groups[(mode, stem)][affix].append(w)
    # keep only stems with ≥MIN_STEM_GROUP distinct affixes and ≥1 word each
    result = {}
    for key, affix_map in groups.items():
        valid_affixes = {a: ws for a, ws in affix_map.items() if len(ws) >= 1}
        if len(valid_affixes) >= MIN_STEM_GROUP:
            result[key] = valid_affixes
    return result


def compute_affix_offsets(stem_groups: dict, word_idx: dict,
                          normed: np.ndarray) -> pd.DataFrame:
    """
    For each (affix_A, affix_B) pair appearing in ≥MIN_PAIRS stem groups,
    compute the mean offset vector and consistency (mean cosine of all
    individual offsets with the mean offset).
    """
    # collect (affix_A, affix_B) → list of offset vectors
    pair_offsets: dict[tuple, list] = defaultdict(list)

    for (mode, stem), affix_map in stem_groups.items():
        affixes = sorted(affix_map)
        for a, b in itertools.combinations(affixes, 2):
            wa_list = affix_map[a]
            wb_list = affix_map[b]
            for wa in wa_list:
                for wb in wb_list:
                    if wa not in word_idx or wb not in word_idx:
                        continue
                    offset = normed[word_idx[wb]] - normed[word_idx[wa]]
                    pair_offsets[(mode, a, b)].append(offset)

    rows = []
    for (mode, a, b), offsets in pair_offsets.items():
        if len(offsets) < MIN_PAIRS:
            continue
        mat = np.array(offsets)
        mean_off = mat.mean(axis=0)
        norm_mean = np.linalg.norm(mean_off)
        if norm_mean == 0:
            continue
        mean_off_n = mean_off / norm_mean
        # consistency = mean cosine similarity of each offset with mean offset
        norms_ind = np.linalg.norm(mat, axis=1, keepdims=True)
        norms_ind[norms_ind == 0] = 1.0
        mat_n = mat / norms_ind
        cos_with_mean = mat_n @ mean_off_n
        consistency = float(cos_with_mean.mean())
        rows.append({
            "mode": mode, "affix_from": a, "affix_to": b,
            "n_pairs": len(offsets),
            "consistency": consistency,
            "mean_offset": mean_off,
        })
    df = pd.DataFrame(rows)
    return df.sort_values("consistency", ascending=False) if not df.empty else df


def analogy_accuracy(top_offsets: pd.DataFrame, stem_groups: dict,
                     word_idx: dict, normed: np.ndarray,
                     words: list) -> pd.DataFrame:
    """For each offset, test: wa - emb(a) + emb(b) ≈ wb?"""
    rows = []
    for _, row in top_offsets.iterrows():
        mode, a, b = row["mode"], row["affix_from"], row["affix_to"]
        mean_off = row["mean_offset"]

        hits = 0
        total = 0
        examples = []
        for (m, stem), affix_map in stem_groups.items():
            if m != mode:
                continue
            if a not in affix_map or b not in affix_map:
                continue
            wa_words = [w for w in affix_map[a] if w in word_idx]
            wb_words = set(affix_map[b]) & set(word_idx)
            if not wa_words or not wb_words:
                continue
            for wa in wa_words[:1]:  # one representative per stem
                query = normed[word_idx[wa]] + mean_off
                qn = np.linalg.norm(query)
                if qn == 0:
                    continue
                query /= qn
                sims = normed @ query
                sims[word_idx[wa]] = -1  # exclude query word
                top = [words[i] for i in np.argsort(-sims)[:TOP_N]]
                matched = [w for w in top if w in wb_words]
                hits   += 1 if matched else 0
                total  += 1
                if matched and len(examples) < 3:
                    examples.append(f"{wa}→{matched[0]}")

        acc = hits / total if total > 0 else 0.0
        rows.append({
            "mode": row["mode"],
            "affix_from": a, "affix_to": b,
            "n_pairs": int(row["n_pairs"]),
            "consistency": row["consistency"],
            "accuracy": acc,
            "examples": ", ".join(examples),
        })
    return pd.DataFrame(rows)


def build_figure(df_acc: pd.DataFrame, stem_groups: dict) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Affix pair consistency vs analogy accuracy",
            "Top suffix paradigms (consistency)",
            "Top prefix paradigms (consistency)",
            "Paradigm group size distribution",
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.10,
    )

    if df_acc.empty:
        fig.add_annotation(text="No paradigms found",
                           xref="paper", yref="paper", x=0.5, y=0.5)
    else:
        suf = df_acc[df_acc["mode"] == "suffix"]
        pre = df_acc[df_acc["mode"] == "prefix"]

        # ── scatter: consistency vs accuracy ──────────────────────────────
        for sub, name, col in [(suf, "suffix", "#1565c0"),
                                (pre, "prefix", "#e53935")]:
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["consistency"], y=sub["accuracy"],
                mode="markers",
                name=name,
                marker=dict(color=col, size=sub["n_pairs"].clip(upper=100) / 10 + 4,
                            opacity=0.7),
                text=[f"-{r.affix_from} → -{r.affix_to}  n={r.n_pairs}"
                      for _, r in sub.iterrows()],
                hovertemplate="%{text}<br>cons=%{x:.3f}  acc=%{y:.3f}<extra></extra>",
            ), row=1, col=1)

        # ── top suffix paradigms ──────────────────────────────────────────
        top_suf = suf.nlargest(20, "consistency") if not suf.empty else pd.DataFrame()
        if not top_suf.empty:
            labels_s = [f"-{r.affix_from}→-{r.affix_to}" for _, r in top_suf.iterrows()]
            fig.add_trace(go.Bar(
                x=labels_s, y=top_suf["consistency"],
                marker_color="#1565c0",
                customdata=list(zip(top_suf["n_pairs"], top_suf["accuracy"])),
                hovertemplate="%{x}: cons=%{y:.3f}  n=%{customdata[0]}  acc=%{customdata[1]:.3f}<extra></extra>",
                showlegend=False,
            ), row=1, col=2)

        # ── top prefix paradigms ──────────────────────────────────────────
        top_pre = pre.nlargest(20, "consistency") if not pre.empty else pd.DataFrame()
        if not top_pre.empty:
            labels_p = [f"{r.affix_from}-→{r.affix_to}-" for _, r in top_pre.iterrows()]
            fig.add_trace(go.Bar(
                x=labels_p, y=top_pre["consistency"],
                marker_color="#e53935",
                customdata=list(zip(top_pre["n_pairs"], top_pre["accuracy"])),
                hovertemplate="%{x}: cons=%{y:.3f}  n=%{customdata[0]}  acc=%{customdata[1]:.3f}<extra></extra>",
                showlegend=False,
            ), row=2, col=1)

    # ── paradigm group size distribution ─────────────────────────────────
    group_sizes = [len(v) for v in stem_groups.values()]
    fig.add_trace(go.Histogram(
        x=group_sizes, nbinsx=20,
        marker_color="#2e7d32",
        hovertemplate="size=%{x}: %{y} groups<extra></extra>",
        showlegend=False,
    ), row=2, col=2)

    fig.update_layout(
        title="Morphological paradigm detection via embedding offset consistency",
        width=1400, height=820,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        legend=dict(orientation="h", x=0.3, y=1.02),
    )
    fig.update_xaxes(tickangle=45, row=1, col=2)
    fig.update_xaxes(tickangle=45, row=2, col=1)
    fig.update_xaxes(title_text="consistency", row=1, col=1)
    fig.update_yaxes(title_text="analogy accuracy", row=1, col=1)
    fig.update_xaxes(title_text="group size (# distinct affixes)", row=2, col=2)
    fig.update_yaxes(title_text="count", row=2, col=2)
    return fig


def main():
    print("Loading data…")
    words, word_idx, normed = load()

    print("Building suffix stem groups…")
    suf_groups = build_stem_groups(words, mode="suffix")
    print(f"  {len(suf_groups)} stems with ≥{MIN_STEM_GROUP} distinct suffixes")

    print("Building prefix stem groups…")
    pre_groups = build_stem_groups(words, mode="prefix")
    print(f"  {len(pre_groups)} stems with ≥{MIN_STEM_GROUP} distinct prefixes")

    all_groups = {**suf_groups, **pre_groups}

    print("Computing affix offset vectors…")
    df_off = compute_affix_offsets(all_groups, word_idx, normed)
    print(f"  {len(df_off)} (mode, affix_A, affix_B) pairs with ≥{MIN_PAIRS} examples")

    if not df_off.empty:
        print("\nTop 10 most consistent affix transformations:")
        for _, r in df_off.head(10).iterrows():
            sep = "-" if r["mode"] == "suffix" else "+"
            print(f"  [{r['mode']}] {sep}{r.affix_from} → {sep}{r.affix_to}  "
                  f"cons={r.consistency:.3f}  n={r.n_pairs}")

        print("\nComputing analogy accuracy…")
        top_for_analogy = df_off.head(60)
        df_acc = analogy_accuracy(top_for_analogy, all_groups, word_idx, normed, words)

        print("\nTop 10 by accuracy:")
        for _, r in df_acc.nlargest(10, "accuracy").iterrows():
            print(f"  [{r['mode']}] {r.affix_from}→{r.affix_to}  "
                  f"acc={r.accuracy:.3f}  cons={r.consistency:.3f}  "
                  f"ex: {r.examples}")

        df_acc.to_csv(DATA / "paradigm_offsets.csv", index=False)
        print(f"\nSaved → {DATA / 'paradigm_offsets.csv'}")
    else:
        df_acc = pd.DataFrame()
        print("  No consistent affix pairs found.")

    print("Building figure…")
    fig = build_figure(df_acc, all_groups)
    out = "paradigm_finder.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
