"""
CV (Consonant-Vowel) skeleton analysis for the Voynich Manuscript.

Maps each EVA character to a consonant (C) or vowel (V) class and analyses
the resulting CV patterns across the vocabulary and corpus.

EVA classification (following Zandbergen/Landini):
  Vowels:     a e i o y
  Consonants: t k c h s d n r l p f m q x z j v b g
  (q is classified C because in practice it always precedes o and acts as
   a fixed consonantal unit; y is classified V because it behaves like a
   word-final vowel)

Analyses:
  1. CV skeleton frequency distribution (histogram of distinct patterns)
  2. Top-30 most frequent CV patterns and their word exemplars
  3. Per-position C/V probability (is pos 0 always C? pos 1 always V?)
  4. Maximum consecutive-C and consecutive-V run lengths (phonotactics)
  5. Per-section CV skeleton distribution (do sections differ?)
  6. Comparison: Voynich CV density vs estimated English (≈40% V)

Output: cv_skeleton.html   data/cv_patterns.csv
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

DATA = Path("data")

# EVA character → C/V
EVA_VOWELS = set("aeio y")  # note: y included as vowel
EVA_VOWELS = set("aeioy")

SECTIONS = ["Herbal", "Balneological", "Stars", "Zodiac",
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


def to_cv(word: str) -> str:
    return "".join("V" if ch in EVA_VOWELS else "C" for ch in word)


def cv_stats(word_freq: Counter) -> pd.DataFrame:
    """Per-word: cv_pattern, v_count, c_count, max_c_run, max_v_run."""
    rows = []
    for w, freq in word_freq.items():
        cv = to_cv(w)
        v_cnt = cv.count("V")
        c_cnt = cv.count("C")
        max_c = max((len(run) for run in cv.split("V") if run), default=0)
        max_v = max((len(run) for run in cv.split("C") if run), default=0)
        rows.append({
            "word":       w,
            "frequency":  freq,
            "cv_pattern": cv,
            "length":     len(w),
            "v_count":    v_cnt,
            "c_count":    c_cnt,
            "v_fraction": v_cnt / len(w) if w else 0.0,
            "max_c_run":  max_c,
            "max_v_run":  max_v,
        })
    return pd.DataFrame(rows)


def positional_cv(word_freq: Counter, max_len: int = 10) -> np.ndarray:
    """
    For each position 0..max_len-1, fraction of characters that are V
    across all words of sufficient length.
    Returns array of shape (max_len,) with V-fractions.
    """
    v_cnt = np.zeros(max_len)
    total = np.zeros(max_len)
    for w, freq in word_freq.items():
        cv = to_cv(w)
        for pos, ch in enumerate(cv):
            if pos < max_len:
                total[pos] += freq
                if ch == "V":
                    v_cnt[pos] += freq
    with np.errstate(invalid="ignore"):
        return np.where(total > 0, v_cnt / total, float("nan"))


def section_cv_dist(sents: list, meta: pd.DataFrame) -> dict[str, Counter]:
    """Per-section: Counter of CV patterns (token-weighted)."""
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    sec_cnt = {s: Counter() for s in SECTIONS}
    for i, sent in enumerate(sents):
        sec = line_sec.get(i, "Unknown")
        if sec not in sec_cnt:
            continue
        for w in sent:
            sec_cnt[sec][to_cv(w)] += 1
    return sec_cnt


def build_figure(df: pd.DataFrame, word_freq: Counter,
                 pos_v_frac: np.ndarray,
                 sec_cv: dict[str, Counter]) -> go.Figure:

    # token-weighted pattern counts
    pattern_tokens = Counter()
    for _, row in df.iterrows():
        pattern_tokens[row["cv_pattern"]] += row["frequency"]
    top30_patterns = [p for p, _ in pattern_tokens.most_common(30)]

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Top-30 CV patterns by token frequency",
            "Per-position V-fraction (pos 0=first char)",
            "V-fraction distribution (word types)",
            "Max consecutive-C run length distribution",
            "Per-section top-10 CV patterns (normalised frequency)",
            "CV pattern length distribution",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.10,
    )

    # ── top-30 patterns bar ──────────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=top30_patterns,
        y=[pattern_tokens[p] for p in top30_patterns],
        marker_color="#1565c0",
        showlegend=False,
        hovertemplate="%{x}: %{y} tokens<extra></extra>",
    ), row=1, col=1)

    # ── positional V-fraction ─────────────────────────────────────────────────
    slots = list(range(len(pos_v_frac)))
    valid = [(i, v) for i, v in enumerate(pos_v_frac) if not math.isnan(v)]
    if valid:
        xs, ys = zip(*valid)
        fig.add_trace(go.Scatter(
            x=list(xs), y=list(ys),
            mode="lines+markers",
            marker=dict(size=8, color="#e53935"),
            line=dict(color="#e53935", width=2),
            showlegend=False,
            hovertemplate="pos %{x}: V-frac=%{y:.3f}<extra></extra>",
        ), row=1, col=2)
        # English reference ≈40% vowels everywhere (rough)
        fig.add_hline(y=0.40, line_dash="dot", line_color="#aaa",
                      annotation_text="English≈40%", row=1, col=2)

    # ── V-fraction histogram ──────────────────────────────────────────────────
    vf = df["v_fraction"].values
    counts, edges = np.histogram(vf, bins=20, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    fig.add_trace(go.Bar(
        x=centers, y=counts,
        marker_color="#2e7d32",
        showlegend=False,
        hovertemplate="V-frac=%{x:.2f}: %{y} types<extra></extra>",
    ), row=2, col=1)
    fig.add_vline(x=float(np.average(df["v_fraction"], weights=df["frequency"])),
                  line_dash="dash", line_color="#e53935", row=2, col=1)

    # ── max-C-run histogram ───────────────────────────────────────────────────
    run_cnt = Counter(int(v) for v in df["max_c_run"])
    xs_run = sorted(run_cnt.keys())
    fig.add_trace(go.Bar(
        x=xs_run, y=[run_cnt[x] for x in xs_run],
        marker_color="#6a1b9a",
        showlegend=False,
        hovertemplate="max C-run=%{x}: %{y} word types<extra></extra>",
    ), row=2, col=2)

    # ── per-section top-10 patterns heatmap ──────────────────────────────────
    # pick top-10 patterns by overall token count
    top10 = [p for p, _ in pattern_tokens.most_common(10)]
    secs_in = [s for s in SECTIONS if s in sec_cv and sec_cv[s]]
    z_mat = np.zeros((len(secs_in), len(top10)))
    for si, sec in enumerate(secs_in):
        total = sum(sec_cv[sec].values())
        for pi, pat in enumerate(top10):
            z_mat[si, pi] = sec_cv[sec].get(pat, 0) / max(total, 1)
    fig.add_trace(go.Heatmap(
        z=z_mat,
        x=top10, y=secs_in,
        colorscale="Blues",
        colorbar=dict(x=0.97, len=0.28, title="norm freq"),
        hovertemplate="%{y} — %{x}: %{z:.4f}<extra></extra>",
        showscale=True,
    ), row=3, col=1)

    # ── CV pattern length distribution ───────────────────────────────────────
    len_cnt = Counter(len(p) for p in pattern_tokens.elements())
    xs_len = sorted(len_cnt.keys())
    fig.add_trace(go.Bar(
        x=xs_len, y=[len_cnt[x] for x in xs_len],
        marker_color="#00838f",
        showlegend=False,
        hovertemplate="len=%{x}: %{y} tokens<extra></extra>",
    ), row=3, col=2)

    # weighted mean V-fraction
    wt_vf = float(np.average(df["v_fraction"], weights=df["frequency"]))

    fig.update_layout(
        title=f"CV skeleton analysis — Voynich EVA words "
              f"(corpus V-fraction={wt_vf:.3f}, English≈0.40)",
        width=1500, height=1050,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
    )
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=1, col=1)
    fig.update_yaxes(title_text="token count", row=1, col=1)
    fig.update_xaxes(title_text="position",    row=1, col=2)
    fig.update_yaxes(title_text="V-fraction",  row=1, col=2)
    fig.update_xaxes(title_text="V-fraction",  row=2, col=1)
    fig.update_yaxes(title_text="word types",  row=2, col=1)
    fig.update_xaxes(title_text="max C-run length", row=2, col=2)
    fig.update_yaxes(title_text="word types",       row=2, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8), row=3, col=1)
    fig.update_xaxes(title_text="CV pattern length", row=3, col=2)
    fig.update_yaxes(title_text="token count",       row=3, col=2)
    return fig


def main():
    print("Loading data…")
    sents, meta, word_freq = load()
    print(f"  {sum(word_freq.values()):,} tokens  {len(word_freq):,} types")

    print("Computing CV skeletons…")
    df = cv_stats(word_freq)

    wt_vf = float(np.average(df["v_fraction"], weights=df["frequency"]))
    print(f"  Corpus V-fraction (token-weighted): {wt_vf:.4f}")
    print(f"  Word types with max C-run ≥ 3: "
          f"{(df['max_c_run'] >= 3).sum()} "
          f"({(df['max_c_run'] >= 3).mean():.1%})")

    # top patterns
    pattern_tokens = Counter()
    for _, row in df.iterrows():
        pattern_tokens[row["cv_pattern"]] += row["frequency"]
    print("\nTop-15 CV patterns (token frequency):")
    for pat, cnt in pattern_tokens.most_common(15):
        frac = cnt / sum(pattern_tokens.values())
        exemplar = df[df["cv_pattern"] == pat].nlargest(1, "frequency")["word"].iloc[0]
        print(f"  {pat:<12} {cnt:5d} ({frac:.2%})  e.g. {exemplar}")

    print("\nPer-position V-fraction:")
    pos_vf = positional_cv(word_freq)
    for i, v in enumerate(pos_vf):
        if not math.isnan(v):
            print(f"  pos {i}: {v:.3f}")

    print("\nPer-section CV distribution…")
    sec_cv = section_cv_dist(sents, meta)
    for sec, cnt in sec_cv.items():
        total = sum(cnt.values())
        if total == 0:
            continue
        top3 = [(p, c/total) for p, c in cnt.most_common(3)]
        print(f"  {sec:<18}: top3 = "
              f"{', '.join(f'{p}({f:.2%})' for p,f in top3)}")

    df.to_csv(DATA / "cv_patterns.csv", index=False)
    print(f"\nSaved → {DATA / 'cv_patterns.csv'}")

    print("Building figure…")
    fig = build_figure(df, word_freq, pos_vf, sec_cv)
    out = "cv_skeleton.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
