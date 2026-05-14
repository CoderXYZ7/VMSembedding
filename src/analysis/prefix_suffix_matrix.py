"""
Prefix × suffix combination matrix for the Voynich Manuscript.

For the top-N most frequent EVA prefixes (1..3 chars) and top-N most
frequent EVA suffixes (1..3 chars from the end), builds a frequency heatmap
showing how often each prefix+suffix combination appears.

This reveals:
  - Which prefix-suffix pairs are over/under-represented (PMI)
  - Whether word structure is a simple prefix+suffix template or more complex
  - Which combinations are section-exclusive

Also computes:
  - Co-occurrence entropy: H(suffix | prefix) and H(prefix | suffix)
  - Top over-represented pairs by PMI
  - Section-conditional PMI: which sections favour which prefix-suffix pairs?

Output: prefix_suffix_matrix.html   data/prefix_suffix_pmi.csv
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
TOP_N     = 20    # top prefixes and suffixes to show
AFFIX_LEN = 2     # prefix/suffix length in characters
MIN_FREQ  = 5     # minimum co-occurrence count to compute PMI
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


def extract_affixes(word_freq: Counter, n: int) -> tuple[Counter, Counter]:
    """Count prefix and suffix tokens weighted by word frequency."""
    pref_cnt: Counter = Counter()
    suf_cnt:  Counter = Counter()
    for w, freq in word_freq.items():
        if len(w) > n:
            pref_cnt[w[:n]] += freq
            suf_cnt[w[-n:]] += freq
    return pref_cnt, suf_cnt


def cooccurrence_matrix(word_freq: Counter,
                        top_prefs: list[str], top_sufs: list[str],
                        n: int) -> np.ndarray:
    """Frequency matrix: mat[i,j] = # tokens with prefix i and suffix j."""
    pi = {p: i for i, p in enumerate(top_prefs)}
    si = {s: i for i, s in enumerate(top_sufs)}
    mat = np.zeros((len(top_prefs), len(top_sufs)), dtype=float)
    for w, freq in word_freq.items():
        if len(w) <= n:
            continue
        p = w[:n]
        s = w[-n:]
        if p in pi and s in si:
            mat[pi[p], si[s]] += freq
    return mat


def pmi_matrix(mat: np.ndarray) -> np.ndarray:
    """PMI(prefix, suffix) = log2( P(p,s) / (P(p) * P(s)) )."""
    total = mat.sum()
    if total == 0:
        return np.zeros_like(mat)
    p_p = mat.sum(axis=1) / total   # P(prefix)
    p_s = mat.sum(axis=0) / total   # P(suffix)
    pmi = np.full_like(mat, float("nan"))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] >= MIN_FREQ and p_p[i] > 0 and p_s[j] > 0:
                pmi[i, j] = math.log2(
                    (mat[i, j] / total) / (p_p[i] * p_s[j])
                )
    return pmi


def cond_entropy(mat: np.ndarray) -> tuple[float, float]:
    """H(suffix|prefix) and H(prefix|suffix)."""
    total = mat.sum()
    if total == 0:
        return float("nan"), float("nan")

    def h_cond(rows_are_cond):
        h = 0.0
        if rows_are_cond:
            row_sums = mat.sum(axis=1)
            for i, rs in enumerate(row_sums):
                if rs == 0:
                    continue
                p_i = rs / total
                for j in range(mat.shape[1]):
                    if mat[i, j] == 0:
                        continue
                    p_ji = mat[i, j] / rs
                    h -= p_i * p_ji * math.log2(p_ji)
        else:
            col_sums = mat.sum(axis=0)
            for j, cs in enumerate(col_sums):
                if cs == 0:
                    continue
                p_j = cs / total
                for i in range(mat.shape[0]):
                    if mat[i, j] == 0:
                        continue
                    p_ij = mat[i, j] / cs
                    h -= p_j * p_ij * math.log2(p_ij)
        return h

    return h_cond(True), h_cond(False)


def section_pmi(sents: list, meta: pd.DataFrame,
                top_prefs: list[str], top_sufs: list[str],
                n: int) -> dict[str, np.ndarray]:
    """Per-section prefix×suffix frequency matrices → PMI."""
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    sec_wf: dict[str, Counter] = {s: Counter() for s in SECTIONS}
    for i, sent in enumerate(sents):
        sec = line_sec.get(i, "Unknown")
        if sec in sec_wf:
            sec_wf[sec].update(sent)
    result = {}
    for sec, wf in sec_wf.items():
        mat = cooccurrence_matrix(wf, top_prefs, top_sufs, n)
        result[sec] = pmi_matrix(mat)
    return result


def build_figure(top_prefs: list, top_sufs: list,
                 freq_mat: np.ndarray, pmi_mat: np.ndarray,
                 sec_pmis: dict, word_freq: Counter, n: int) -> go.Figure:

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            f"Prefix ({n}-char) × Suffix ({n}-char) co-occurrence frequency",
            f"PMI(prefix, suffix) — over/under-representation",
            "H(suffix | prefix) profile per prefix",
            "Top-30 highest PMI prefix-suffix pairs",
            "Per-section PMI difference: Herbal vs Balneological",
            "Prefix frequency vs H(suffix|prefix)",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.10,
        specs=[
            [{"type": "xy"},    {"type": "xy"}],
            [{"type": "xy"},    {"type": "xy"}],
            [{"type": "xy"},    {"type": "xy"}],
        ],
    )

    # ── frequency heatmap ─────────────────────────────────────────────────────
    fig.add_trace(go.Heatmap(
        z=np.log1p(freq_mat),
        x=top_sufs, y=top_prefs,
        colorscale="YlOrRd",
        colorbar=dict(x=0.44, len=0.30, title="log(1+freq)"),
        hovertemplate="prefix=%{y} suf=%{x}: freq=%{z:.0f}<extra></extra>",
        showscale=True,
    ), row=1, col=1)

    # ── PMI heatmap ───────────────────────────────────────────────────────────
    pmi_plot = np.where(np.isnan(pmi_mat), 0, pmi_mat)
    fig.add_trace(go.Heatmap(
        z=pmi_plot,
        x=top_sufs, y=top_prefs,
        colorscale="RdBu",
        zmid=0,
        colorbar=dict(x=0.97, len=0.30, title="PMI (bits)"),
        hovertemplate="prefix=%{y} suf=%{x}: PMI=%{z:.2f}<extra></extra>",
        showscale=True,
    ), row=1, col=2)

    # ── H(suffix|prefix) per prefix bar ──────────────────────────────────────
    total = freq_mat.sum()
    row_sums = freq_mat.sum(axis=1)
    h_suf_given_pref = []
    for i, rs in enumerate(row_sums):
        if rs == 0:
            h_suf_given_pref.append(float("nan"))
            continue
        h = 0.0
        for j in range(freq_mat.shape[1]):
            if freq_mat[i, j] == 0:
                continue
            p = freq_mat[i, j] / rs
            h -= p * math.log2(p)
        h_suf_given_pref.append(h)
    fig.add_trace(go.Bar(
        x=top_prefs,
        y=h_suf_given_pref,
        marker_color="#1565c0",
        showlegend=False,
        hovertemplate="%{x}: H(suf|pref)=%{y:.3f}<extra></extra>",
    ), row=2, col=1)

    # ── top-30 PMI pairs bar ──────────────────────────────────────────────────
    pairs = []
    for i, p in enumerate(top_prefs):
        for j, s in enumerate(top_sufs):
            if not math.isnan(pmi_mat[i, j]):
                pairs.append((p, s, pmi_mat[i, j], freq_mat[i, j]))
    pairs.sort(key=lambda x: -x[2])
    top30 = pairs[:30]
    fig.add_trace(go.Bar(
        x=[f"{p}+{s}" for p, s, *_ in top30],
        y=[v for _, _, v, _ in top30],
        marker_color="#e53935",
        showlegend=False,
        hovertemplate="%{x}: PMI=%{y:.2f}<extra></extra>",
    ), row=2, col=2)

    # ── Herbal vs Balneological PMI diff ─────────────────────────────────────
    herb_pmi  = sec_pmis.get("Herbal",        np.zeros_like(pmi_mat))
    baln_pmi  = sec_pmis.get("Balneological", np.zeros_like(pmi_mat))
    diff = np.where(
        np.isnan(herb_pmi) | np.isnan(baln_pmi),
        0,
        np.nan_to_num(herb_pmi) - np.nan_to_num(baln_pmi)
    )
    fig.add_trace(go.Heatmap(
        z=diff,
        x=top_sufs, y=top_prefs,
        colorscale="RdBu", zmid=0,
        colorbar=dict(x=0.44, len=0.28, title="PMI diff"),
        hovertemplate="prefix=%{y} suf=%{x}: Δ=%{z:.2f}<extra></extra>",
        showscale=True,
    ), row=3, col=1)

    # ── prefix freq vs H scatter ──────────────────────────────────────────────
    pref_cnt = Counter()
    for w, f in word_freq.items():
        if len(w) > n:
            pref_cnt[w[:n]] += f
    pref_freqs = [pref_cnt.get(p, 0) for p in top_prefs]
    fig.add_trace(go.Scatter(
        x=pref_freqs, y=h_suf_given_pref,
        mode="markers+text",
        text=top_prefs, textposition="top center", textfont=dict(size=8),
        marker=dict(size=8, color="#6a1b9a"),
        showlegend=False,
        hovertemplate="%{text}: freq=%{x}  H=%{y:.3f}<extra></extra>",
    ), row=3, col=2)

    fig.update_layout(
        title=f"Prefix×suffix ({n}-char) combinatorial matrix — Voynich EVA words",
        width=1600, height=1100,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
    )
    fig.update_xaxes(tickangle=45, tickfont=dict(size=9), row=1, col=1)
    fig.update_yaxes(tickfont=dict(size=9), row=1, col=1)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=9), row=1, col=2)
    fig.update_yaxes(tickfont=dict(size=9), row=1, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=2, col=1)
    fig.update_yaxes(title_text="H(suf|pref) bits", row=2, col=1)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=2, col=2)
    fig.update_yaxes(title_text="PMI (bits)", row=2, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=9), row=3, col=1)
    fig.update_yaxes(tickfont=dict(size=9), row=3, col=1)
    fig.update_xaxes(title_text="prefix frequency", row=3, col=2)
    fig.update_yaxes(title_text="H(suf|pref) bits", row=3, col=2)
    return fig


def main():
    print("Loading data…")
    sents, meta, word_freq = load()
    print(f"  {sum(word_freq.values()):,} tokens  {len(word_freq):,} types")

    n = AFFIX_LEN
    pref_cnt, suf_cnt = extract_affixes(word_freq, n)
    top_prefs = [p for p, _ in pref_cnt.most_common(TOP_N)]
    top_sufs  = [s for s, _ in suf_cnt.most_common(TOP_N)]
    print(f"  Top-{TOP_N} {n}-char prefixes: {' '.join(top_prefs[:8])}…")
    print(f"  Top-{TOP_N} {n}-char suffixes: {' '.join(top_sufs[:8])}…")

    print("Building co-occurrence matrix…")
    freq_mat = cooccurrence_matrix(word_freq, top_prefs, top_sufs, n)
    print(f"  Matrix sum: {freq_mat.sum():.0f} tokens")

    print("Computing PMI…")
    pmi_m = pmi_matrix(freq_mat)
    h_suf_pref, h_pref_suf = cond_entropy(freq_mat)
    print(f"  H(suffix|prefix) = {h_suf_pref:.3f} bits")
    print(f"  H(prefix|suffix) = {h_pref_suf:.3f} bits")

    pairs = []
    for i, p in enumerate(top_prefs):
        for j, s in enumerate(top_sufs):
            if not math.isnan(pmi_m[i, j]):
                pairs.append((p, s, pmi_m[i, j], int(freq_mat[i, j])))
    pairs.sort(key=lambda x: -x[2])
    print("\nTop-10 prefix-suffix pairs by PMI:")
    for p, s, pv, fc in pairs[:10]:
        print(f"  {p}+{s}  PMI={pv:.2f}  freq={fc}")

    print("\nPer-section PMI…")
    sec_pmis = section_pmi(sents, meta, top_prefs, top_sufs, n)

    # save
    rows = [{"prefix": p, "suffix": s, "pmi": pmi_m[i, j],
             "freq": int(freq_mat[i, j])}
            for i, p in enumerate(top_prefs)
            for j, s in enumerate(top_sufs)
            if not math.isnan(pmi_m[i, j])]
    pd.DataFrame(rows).sort_values("pmi", ascending=False).to_csv(
        DATA / "prefix_suffix_pmi.csv", index=False)
    print(f"\nSaved → {DATA / 'prefix_suffix_pmi.csv'}")

    print("Building figure…")
    fig = build_figure(top_prefs, top_sufs, freq_mat, pmi_m,
                       sec_pmis, word_freq, n)
    out = "prefix_suffix_matrix.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
