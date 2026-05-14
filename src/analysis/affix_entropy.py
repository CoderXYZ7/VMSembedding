"""
Affix entropy (trie-based word structure) for the Voynich Manuscript.

For each EVA character prefix of length 1..MAX_AFFIX, computes:
  - Continuation entropy H(next char | prefix): how many choices follow?
  - Type count: number of distinct words sharing this prefix
  - Token count: total occurrences of words with this prefix
  - Mutual information: MI(prefix, suffix) using character n-gram model

High continuation entropy at a short prefix → many branches → open/free slot.
Low continuation entropy → deterministic follow-on (constrained sub-word unit).

The same analysis is done for suffixes (reading words backwards).

This is a corpus-linguistic technique related to Morfessor and MDL segmentation;
applied to Voynich it reveals where the word-internal "morpheme boundaries" are.

Also computes:
  - Entropy profile curves: continuation H at each prefix length (prefix vs suffix)
  - Character-sequence "valleys" where entropy dips (putative morpheme junctions)
  - Cross-section prefix distribution: which sections use which prefixes most?

Output: affix_entropy.html   data/affix_entropy.csv
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA      = Path("data")
MAX_AFFIX = 6     # maximum prefix/suffix length to analyse
MIN_TYPES = 5     # minimum distinct word types sharing a prefix to report
SECTIONS  = ["Herbal", "Balneological", "Stars", "Zodiac",
             "Cosmological", "Text-only"]
SECTION_COLORS = {
    "Herbal":        "#2e7d32",
    "Balneological": "#1565c0",
    "Stars":         "#f57f17",
    "Zodiac":        "#6a1b9a",
    "Cosmological":  "#880e4f",
    "Text-only":     "#00838f",
    "Unknown":       "#78909c",
}


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    word_freq = Counter(w for sent in sents for w in sent)
    return sents, meta, word_freq


def continuation_entropy(word_freq: Counter, mode: str = "prefix",
                         max_len: int = MAX_AFFIX) -> dict[str, dict]:
    """
    For each affix of length 1..max_len compute:
      n_types, n_tokens, continuation entropy H(next_char | affix)
    mode = 'prefix': read words left-to-right
    mode = 'suffix': read words right-to-left (affix = reversed suffix)
    """
    result: dict[str, dict] = {}
    for length in range(1, max_len + 1):
        # affix → Counter of next_char
        next_char: dict[str, Counter] = defaultdict(Counter)
        affix_types: dict[str, set] = defaultdict(set)
        affix_tokens: dict[str, int] = defaultdict(int)
        for w, freq in word_freq.items():
            s = w if mode == "prefix" else w[::-1]
            if len(s) < length:
                continue
            affix = s[:length]
            nxt   = s[length] if len(s) > length else "<end>"
            next_char[affix][nxt] += freq
            affix_types[affix].add(w)
            affix_tokens[affix] += freq
        for affix, cnt in next_char.items():
            if len(affix_types[affix]) < MIN_TYPES:
                continue
            total = sum(cnt.values())
            h = 0.0
            for v in cnt.values():
                p = v / total
                h -= p * math.log2(p)
            key = affix
            result[key] = {
                "affix":       affix,
                "mode":        mode,
                "length":      length,
                "n_types":     len(affix_types[affix]),
                "n_tokens":    affix_tokens[affix],
                "cont_entropy": h,
                "n_continuations": len(cnt),
                "dom_next":    cnt.most_common(1)[0][0],
                "dom_prob":    cnt.most_common(1)[0][1] / total,
            }
    return result


def mean_cont_entropy_by_length(result: dict, mode: str) -> list[float]:
    """Mean continuation entropy at each affix length for one mode."""
    by_len: dict[int, list] = defaultdict(list)
    for rec in result.values():
        if rec["mode"] == mode:
            by_len[rec["length"]].append(rec["cont_entropy"])
    return [float(np.mean(by_len.get(l, [float("nan")])))
            for l in range(1, MAX_AFFIX + 1)]


def section_prefix_counts(sents: list, meta: pd.DataFrame,
                           top_prefixes: list[str]) -> pd.DataFrame:
    """For each section and each prefix in top_prefixes, count token frequency."""
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    # sec → prefix → count
    sec_cnt: dict[str, Counter] = {s: Counter() for s in SECTIONS}
    for i, sent in enumerate(sents):
        sec = line_sec.get(i, "Unknown")
        if sec not in sec_cnt:
            continue
        for w in sent:
            for p in top_prefixes:
                if w.startswith(p):
                    sec_cnt[sec][p] += 1
    rows = []
    for sec, cnt in sec_cnt.items():
        for p in top_prefixes:
            rows.append({"section": sec, "prefix": p, "count": cnt.get(p, 0)})
    df = pd.DataFrame(rows)
    # normalise by section token count
    sec_total = (meta.groupby("section")["word"].count().to_dict())
    df["freq"] = df.apply(lambda r: r["count"] / max(sec_total.get(r["section"], 1), 1), axis=1)
    return df


def build_figure(pref_result: dict, suf_result: dict,
                 pref_curve: list, suf_curve: list,
                 sents: list, meta: pd.DataFrame,
                 word_freq: Counter) -> go.Figure:

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Mean continuation entropy by prefix length (forward/backward)",
            "Top-30 prefixes by continuation entropy (len=2)",
            "Top-30 suffixes by continuation entropy (len=2)",
            "Continuation entropy vs type count scatter (prefixes)",
            "Per-section normalised prefix frequency (top-12 prefixes)",
            "Dominant next-char probability vs continuation entropy",
        ],
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    lengths = list(range(1, MAX_AFFIX + 1))

    # ── entropy curves ────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=lengths, y=pref_curve, mode="lines+markers",
        name="prefix (forward)",
        marker=dict(size=8, color="#1565c0"),
        line=dict(color="#1565c0", width=2),
        hovertemplate="len=%{x}  H=%{y:.3f}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=lengths, y=suf_curve, mode="lines+markers",
        name="suffix (backward)",
        marker=dict(size=8, color="#e53935"),
        line=dict(color="#e53935", width=2),
        hovertemplate="len=%{x}  H=%{y:.3f}<extra></extra>",
    ), row=1, col=1)

    # ── top-30 prefixes at len=2 ─────────────────────────────────────────────
    len2_pref = sorted(
        [r for r in pref_result.values() if r["length"] == 2],
        key=lambda r: -r["cont_entropy"]
    )[:30]
    fig.add_trace(go.Bar(
        x=[r["affix"] for r in len2_pref],
        y=[r["cont_entropy"] for r in len2_pref],
        marker_color="#1565c0",
        showlegend=False,
        hovertemplate="%{x}: H=%{y:.3f}<extra></extra>",
    ), row=1, col=2)

    # ── top-30 suffixes at len=2 ─────────────────────────────────────────────
    len2_suf = sorted(
        [r for r in suf_result.values() if r["length"] == 2],
        key=lambda r: -r["cont_entropy"]
    )[:30]
    fig.add_trace(go.Bar(
        x=[r["affix"] for r in len2_suf],
        y=[r["cont_entropy"] for r in len2_suf],
        marker_color="#e53935",
        showlegend=False,
        hovertemplate="%{x}: H=%{y:.3f}<extra></extra>",
    ), row=2, col=1)

    # ── scatter: entropy vs type count ───────────────────────────────────────
    pref_all = [r for r in pref_result.values() if r["length"] <= 4]
    fig.add_trace(go.Scatter(
        x=[r["n_types"] for r in pref_all],
        y=[r["cont_entropy"] for r in pref_all],
        mode="markers",
        text=[r["affix"] for r in pref_all],
        marker=dict(size=5, opacity=0.6, color="#6a1b9a"),
        hovertemplate="%{text}: types=%{x}  H=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=2, col=2)

    # ── per-section prefix heatmap ───────────────────────────────────────────
    top12 = [r["affix"] for r in sorted(
        [r for r in pref_result.values() if r["length"] == 2],
        key=lambda r: -r["n_tokens"])[:12]]
    sec_pref_df = section_prefix_counts(sents, meta, top12)
    pivot = sec_pref_df.pivot(index="section", columns="prefix", values="freq").fillna(0)
    pivot = pivot.reindex(columns=top12, fill_value=0)
    sections_in = [s for s in SECTIONS if s in pivot.index]
    z_mat = pivot.loc[sections_in, top12].values
    fig.add_trace(go.Heatmap(
        z=z_mat,
        x=top12,
        y=sections_in,
        colorscale="YlOrRd",
        colorbar=dict(x=0.97, len=0.28, title="norm freq"),
        hovertemplate="%{y} — %{x}: %{z:.4f}<extra></extra>",
        showscale=True,
    ), row=3, col=1)

    # ── dom_prob vs cont_entropy ─────────────────────────────────────────────
    pref_l3 = [r for r in pref_result.values() if r["length"] == 3]
    fig.add_trace(go.Scatter(
        x=[r["cont_entropy"] for r in pref_l3],
        y=[r["dom_prob"]     for r in pref_l3],
        mode="markers",
        text=[r["affix"] for r in pref_l3],
        marker=dict(size=6, opacity=0.7, color="#00838f"),
        hovertemplate="%{text}: H=%{x:.3f}  P(dom)=%{y:.3f}<extra></extra>",
        showlegend=False,
    ), row=3, col=2)

    fig.update_layout(
        title="Affix continuation entropy — EVA word trie structure (Voynich Manuscript)",
        width=1500, height=1050,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="group",
        legend=dict(orientation="v", x=1.01, font_size=9),
    )
    fig.update_xaxes(title_text="affix length",         row=1, col=1)
    fig.update_yaxes(title_text="mean H (bits)",        row=1, col=1)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=1, col=2)
    fig.update_yaxes(title_text="continuation H (bits)", row=1, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=2, col=1)
    fig.update_yaxes(title_text="continuation H (bits)", row=2, col=1)
    fig.update_xaxes(title_text="distinct word types",   row=2, col=2)
    fig.update_yaxes(title_text="continuation H (bits)", row=2, col=2)
    fig.update_xaxes(title_text="continuation H (bits)", row=3, col=2)
    fig.update_yaxes(title_text="P(dominant next char)", row=3, col=2)
    return fig


def main():
    print("Loading data…")
    sents, meta, word_freq = load()
    print(f"  {sum(word_freq.values()):,} tokens  {len(word_freq):,} types")

    print("Computing prefix continuation entropy…")
    pref_result = continuation_entropy(word_freq, mode="prefix")
    print(f"  {len(pref_result)} prefix entries")

    print("Computing suffix continuation entropy…")
    suf_result = continuation_entropy(word_freq, mode="suffix")
    print(f"  {len(suf_result)} suffix entries")

    pref_curve = mean_cont_entropy_by_length(
        {**{k: v for k, v in pref_result.items()}}, mode="prefix"
    )
    # wrap with mode for suffix
    suf_with_mode = {k: {**v, "mode": "suffix"} for k, v in suf_result.items()}
    suf_curve = mean_cont_entropy_by_length(suf_with_mode, mode="suffix")

    print("\nMean continuation entropy by prefix length:")
    for i, (hp, hs) in enumerate(zip(pref_curve, suf_curve), 1):
        print(f"  len={i}: prefix H={hp:.3f}  suffix H={hs:.3f}")

    # top prefixes with lowest entropy (most constrained)
    len2_pref = sorted(
        [r for r in pref_result.values() if r["length"] == 2],
        key=lambda r: r["cont_entropy"]
    )
    print("\nMost constrained 2-char prefixes (lowest continuation H):")
    for r in len2_pref[:10]:
        print(f"  {r['affix']}  H={r['cont_entropy']:.3f}  "
              f"dom_next={r['dom_next']}({r['dom_prob']:.1%})  "
              f"types={r['n_types']}")

    # save CSV
    rows = list(pref_result.values()) + [
        {**v, "mode": "suffix"} for v in suf_result.values()
    ]
    pd.DataFrame(rows).to_csv(DATA / "affix_entropy.csv", index=False)
    print(f"\nSaved → {DATA / 'affix_entropy.csv'}")

    print("Building figure…")
    fig = build_figure(pref_result, suf_result, pref_curve, suf_curve,
                       sents, meta, word_freq)
    out = "affix_entropy.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
