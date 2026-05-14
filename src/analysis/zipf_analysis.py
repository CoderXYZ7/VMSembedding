"""
Zipf / power-law analysis for the Voynich Manuscript.

Fits Zipf's law P(k) ∝ k^{-α} and the Mandelbrot extension
P(k) ∝ (k + β)^{-α} to the Voynich word frequency distribution
using Maximum Likelihood Estimation (Clauset et al. 2009 approach).

Also computes:
  1. Rank-frequency log-log plot with MLE fit overlay
  2. Heaps' law: vocabulary growth V(N) ∝ N^β as corpus is consumed
     (estimated β for Voynich vs English typical β≈0.67)
  3. Per-section rank-frequency (are section-specific frequency distributions
     equally Zipfian, or do some sections deviate?)
  4. Frequency spectrum (frequency-of-frequency): how many words appear
     exactly k times? Compares with theoretical Zipfian prediction.
  5. Comparison table: Voynich α vs reference corpora

Output: zipf_analysis.html   data/zipf_fit.csv
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA    = Path("data")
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
# Reference Zipf exponents for comparison
REFERENCES = {
    "English (Brown corpus)":  1.94,
    "English (British Natl.)": 1.95,
    "Random permutation":      1.00,   # rank-frequency slope ≈ -1 for shuffled
    "Voynich (this fit)":      None,   # filled in
}


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    meta = pd.read_csv(DATA / "metadata.csv")
    return sents, meta


def mle_zipf_alpha(freqs: list[int], x_min: int = 1) -> float:
    """
    MLE estimate of Zipf exponent α for discrete power law.
    Clauset, Shalizi & Newman 2009, Eq. 3.1 (discrete):
        α ≈ 1 + n * [Σ ln(x_i / (x_min - 0.5))]^{-1}
    """
    xs = [x for x in freqs if x >= x_min]
    n = len(xs)
    if n == 0:
        return float("nan")
    s = sum(math.log(x / (x_min - 0.5)) for x in xs)
    if s == 0:
        return float("nan")
    return 1.0 + n / s


def mandelbrot_fit(ranks: np.ndarray, freqs: np.ndarray) -> tuple[float, float, float]:
    """
    Fit Mandelbrot law f(r) = C * (r + β)^{-α} via OLS on log-log scale.
    Returns (α, β, C).
    """
    from scipy.optimize import minimize

    log_f = np.log(freqs.astype(float))

    def loss(params):
        a, b = params
        if a <= 0 or b < 0:
            return 1e9
        pred = -a * np.log(ranks + b)
        resid = log_f - pred - (log_f.mean() - pred.mean())
        return float(np.sum(resid ** 2))

    result = minimize(loss, x0=[1.5, 2.5], method="Nelder-Mead",
                      options={"maxiter": 5000})
    a, b = result.x
    C = np.exp(log_f.mean() + a * np.log(ranks + b).mean())
    return float(a), float(b), float(C)


def heaps_curve(tokens: list[str]) -> tuple[list[int], list[int]]:
    """V(N): vocabulary size as a function of N tokens consumed."""
    seen = set()
    ns, vs = [], []
    step = max(1, len(tokens) // 500)
    for i, w in enumerate(tokens):
        seen.add(w)
        if i % step == 0:
            ns.append(i + 1)
            vs.append(len(seen))
    ns.append(len(tokens))
    vs.append(len(seen))
    return ns, vs


def heaps_beta(ns: list[int], vs: list[int]) -> float:
    """OLS slope of log V vs log N (Heaps exponent β)."""
    x = np.log(ns)
    y = np.log(vs)
    slope = np.cov(x, y)[0, 1] / np.var(x)
    return float(slope)


def section_freqs(sents: list, meta: pd.DataFrame) -> dict[str, Counter]:
    line_sec = (meta.groupby("line_idx")["section"]
                .agg(lambda x: x.mode().iloc[0]).to_dict())
    sec_cnt = {s: Counter() for s in SECTIONS}
    for i, sent in enumerate(sents):
        sec = line_sec.get(i, "Unknown")
        if sec in sec_cnt:
            sec_cnt[sec].update(sent)
    return sec_cnt


def freq_spectrum(cnt: Counter) -> tuple[list[int], list[int]]:
    """Frequency-of-frequency: how many words appear exactly k times."""
    fof = Counter(cnt.values())
    ks = sorted(fof.keys())
    return ks, [fof[k] for k in ks]


def build_figure(cnt: Counter, sents: list, meta: pd.DataFrame,
                 alpha: float, alpha_m: float, beta_m: float,
                 heaps_ns: list, heaps_vs: list, heaps_b: float) -> go.Figure:

    freqs = sorted(cnt.values(), reverse=True)
    ranks = list(range(1, len(freqs) + 1))

    # Zipf predicted
    C_zipf = freqs[0]  # anchor at rank 1
    zipf_pred = [C_zipf / r ** alpha for r in ranks]

    # Mandelbrot predicted
    C_m = freqs[0] * (1 + beta_m) ** alpha_m
    mand_pred = [C_m / (r + beta_m) ** alpha_m for r in ranks]

    sec_cnts = section_freqs(sents, meta)

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            f"Rank-frequency (Zipf α={alpha:.3f}, Mandelbrot α={alpha_m:.3f} β={beta_m:.2f})",
            f"Heaps' law: V(N) ∝ N^β  (β={heaps_b:.3f})",
            "Per-section rank-frequency",
            "Frequency spectrum (frequency-of-frequency)",
            "Zipf α comparison: Voynich vs reference corpora",
            "Cumulative rank-frequency (log-log)",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.10,
    )

    # ── rank-frequency ────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=ranks[:500], y=freqs[:500],
        mode="markers",
        marker=dict(size=3, color="#1565c0", opacity=0.5),
        name="observed",
        hovertemplate="rank %{x}: freq=%{y}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=ranks[:500], y=zipf_pred[:500],
        mode="lines", line=dict(color="#e53935", width=2),
        name=f"Zipf α={alpha:.3f}",
        hovertemplate="Zipf rank %{x}: %{y:.1f}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=ranks[:500], y=mand_pred[:500],
        mode="lines", line=dict(color="#2e7d32", width=2, dash="dash"),
        name=f"Mandelbrot α={alpha_m:.3f}",
        hovertemplate="Mandelbrot rank %{x}: %{y:.1f}<extra></extra>",
    ), row=1, col=1)

    # ── Heaps curve ──────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=heaps_ns, y=heaps_vs,
        mode="lines",
        line=dict(color="#6a1b9a", width=2),
        name=f"Voynich β={heaps_b:.3f}",
        hovertemplate="N=%{x}: V=%{y}<extra></extra>",
        showlegend=True,
    ), row=1, col=2)
    # reference: English β≈0.67
    ref_ns = np.array(heaps_ns)
    ref_vs = heaps_vs[0] * (ref_ns / heaps_ns[0]) ** 0.67
    fig.add_trace(go.Scatter(
        x=heaps_ns, y=ref_vs,
        mode="lines", line=dict(color="#e53935", dash="dash"),
        name="English β=0.67",
        hovertemplate="English ref N=%{x}: %{y:.0f}<extra></extra>",
    ), row=1, col=2)

    # ── per-section rank-frequency ────────────────────────────────────────────
    for sec, sc in sec_cnts.items():
        if not sc:
            continue
        sf = sorted(sc.values(), reverse=True)[:200]
        fig.add_trace(go.Scatter(
            x=list(range(1, len(sf)+1)), y=sf,
            mode="lines",
            name=sec,
            line=dict(color=SECTION_COLORS.get(sec, "#aaa"), width=1.5),
            hovertemplate=f"{sec} rank=%{{x}}: %{{y}}<extra></extra>",
        ), row=2, col=1)

    # ── frequency-of-frequency ───────────────────────────────────────────────
    ks, fof_vals = freq_spectrum(cnt)
    fig.add_trace(go.Bar(
        x=ks[:40], y=fof_vals[:40],
        marker_color="#00838f",
        showlegend=False,
        hovertemplate="freq=%{x}: %{y} types<extra></extra>",
    ), row=2, col=2)
    # Zipf prediction: # types at freq k ≈ C * k^{-α} - C*(k+1)^{-α}
    # simplified: types(k) ∝ k^{-(α+1)}
    scale = fof_vals[0] if fof_vals else 1
    fof_pred = [scale * (ks[0] ** (alpha + 1)) / (k ** (alpha + 1)) for k in ks[:40]]
    fig.add_trace(go.Scatter(
        x=ks[:40], y=fof_pred,
        mode="lines", line=dict(color="#e53935", width=2),
        name="Zipf prediction",
        hovertemplate="freq=%{x}: pred=%{y:.1f}<extra></extra>",
    ), row=2, col=2)

    # ── comparison bar ────────────────────────────────────────────────────────
    ref_names = list(REFERENCES.keys())
    ref_vals  = [REFERENCES[k] if REFERENCES[k] is not None else alpha
                 for k in ref_names]
    ref_colors = ["#1565c0", "#2e7d32", "#e53935", "#6a1b9a"]
    fig.add_trace(go.Bar(
        x=ref_names, y=ref_vals,
        marker_color=ref_colors,
        showlegend=False,
        hovertemplate="%{x}: α=%{y:.3f}<extra></extra>",
    ), row=3, col=1)

    # ── cumulative rank-frequency ─────────────────────────────────────────────
    cum = np.cumsum(freqs[:500]) / sum(freqs)
    fig.add_trace(go.Scatter(
        x=ranks[:500], y=cum,
        mode="lines", line=dict(color="#f57f17", width=2),
        showlegend=False,
        hovertemplate="top %{x} types: %{y:.3f} of tokens<extra></extra>",
    ), row=3, col=2)
    # reference line: 80-20 rule annotation
    fig.add_hline(y=0.8, line_dash="dot", line_color="#aaa", row=3, col=2)

    fig.update_layout(
        title="Zipf / power-law analysis — Voynich word frequency distribution",
        width=1500, height=1050,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        barmode="group",
        legend=dict(orientation="v", x=1.01, font_size=9),
    )
    for r, c in [(1,1),(1,2),(2,1),(2,2),(3,2)]:
        fig.update_xaxes(type="log", row=r, col=c)
        fig.update_yaxes(type="log", row=r, col=c)
    fig.update_xaxes(title_text="rank",       row=1, col=1)
    fig.update_yaxes(title_text="frequency",  row=1, col=1)
    fig.update_xaxes(title_text="N tokens",   row=1, col=2)
    fig.update_yaxes(title_text="V types",    row=1, col=2)
    fig.update_xaxes(title_text="rank",       row=2, col=1)
    fig.update_yaxes(title_text="frequency",  row=2, col=1)
    fig.update_xaxes(title_text="frequency k",     row=2, col=2)
    fig.update_yaxes(title_text="# word types",    row=2, col=2)
    fig.update_xaxes(type="linear", tickangle=20, row=3, col=1)
    fig.update_yaxes(type="linear", title_text="Zipf α", row=3, col=1)
    fig.update_xaxes(title_text="rank",          row=3, col=2)
    fig.update_yaxes(title_text="cum. fraction", row=3, col=2)
    return fig


def main():
    print("Loading data…")
    sents, meta = load()
    tokens = [w for sent in sents for w in sent]
    cnt = Counter(tokens)
    freqs_sorted = sorted(cnt.values(), reverse=True)
    V = len(cnt)
    N = len(tokens)
    print(f"  {N:,} tokens  {V:,} types")

    print("MLE Zipf α estimation…")
    alpha = mle_zipf_alpha(freqs_sorted, x_min=1)
    print(f"  Zipf α (MLE) = {alpha:.4f}")
    REFERENCES["Voynich (this fit)"] = alpha

    print("Mandelbrot fit…")
    ranks = np.arange(1, len(freqs_sorted) + 1, dtype=float)
    freqs_arr = np.array(freqs_sorted, dtype=float)
    alpha_m, beta_m, C_m = mandelbrot_fit(ranks, freqs_arr)
    print(f"  Mandelbrot α={alpha_m:.4f}  β={beta_m:.4f}")

    print("Heaps' law curve…")
    heaps_ns, heaps_vs = heaps_curve(tokens)
    heaps_b = heaps_beta(heaps_ns, heaps_vs)
    print(f"  Heaps β = {heaps_b:.4f}  (English typical: 0.67)")

    # frequency-of-frequency summary
    ks, fof = freq_spectrum(cnt)
    n_hapax = fof[ks.index(1)] if 1 in ks else 0
    print(f"\n  Hapax legomena: {n_hapax} ({n_hapax/V:.1%} of types)")
    print(f"  Dis legomena:   {fof[ks.index(2)] if 2 in ks else 0}")

    # save
    rows = [{"rank": i+1, "word": w, "frequency": f}
            for i, (w, f) in enumerate(cnt.most_common())]
    pd.DataFrame(rows).assign(
        zipf_alpha=alpha,
        mandelbrot_alpha=alpha_m,
        mandelbrot_beta=beta_m,
        heaps_beta=heaps_b,
    ).to_csv(DATA / "zipf_fit.csv", index=False)
    print(f"\nSaved → {DATA / 'zipf_fit.csv'}")

    print("Building figure…")
    fig = build_figure(cnt, sents, meta, alpha, alpha_m, beta_m,
                       heaps_ns, heaps_vs, heaps_b)
    out = "zipf_analysis.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
