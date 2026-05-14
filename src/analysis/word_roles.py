"""
Functional word-role profiling via Gaussian Mixture Models.

Uses six distributional features derived entirely from positional and
contextual statistics — no embedding coordinates — to cluster vocabulary
words into latent functional roles:

  1. log(frequency)               — overall corpus weight
  2. initial_fraction             — tendency to start a line
  3. context_entropy              — breadth of context variety
  4. next_entropy                 — predictability of successor
  5. prev_entropy                 — predictability of predecessor
  6. entropy_asymmetry            — next_entropy − prev_entropy
                                    (positive → prefix-frame; negative → suffix-frame)

GMM with K=5 components (BIC-selected over K=2..10) produces interpretable
role clusters:
  • High-frequency function words (line-initial, high context entropy)
  • Prefix-frame morphemes (low next_entropy, low prev_entropy)
  • Suffix-frame / line-final words (negative asymmetry)
  • Low-frequency content words (high entropy, distributed contexts)
  • Rare / section-specific hapax-adjacent words

Output: word_roles.html  (scatter + parallel-coords + role summary table)
        data/word_roles.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA = Path("data")
K_RANGE = range(2, 11)
ROLE_COLORS = [
    "#1565c0", "#e53935", "#2e7d32", "#f57f17",
    "#6a1b9a", "#00838f", "#4e342e", "#37474f", "#880e4f", "#1b5e20",
]


def load():
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    coords = np.load(DATA / "embeddings_2d.npy")
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]
    return stats, coords, words_ordered


def build_features(stats: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    df = stats[["frequency", "initial_fraction",
                "context_entropy", "next_entropy", "prev_entropy"]].copy()
    df = df.dropna()
    df["log_freq"] = np.log1p(df["frequency"])
    df["asymmetry"] = df["next_entropy"] - df["prev_entropy"]
    feat_cols = ["log_freq", "initial_fraction", "context_entropy",
                 "next_entropy", "prev_entropy", "asymmetry"]
    X = df[feat_cols].values
    return X, df, feat_cols


def select_k(X_scaled: np.ndarray) -> int:
    bics = []
    for k in K_RANGE:
        gmm = GaussianMixture(n_components=k, covariance_type="full",
                              random_state=42, n_init=5)
        gmm.fit(X_scaled)
        bics.append(gmm.bic(X_scaled))
    best_k = list(K_RANGE)[int(np.argmin(bics))]
    return best_k, bics


def fit_gmm(X_scaled: np.ndarray, k: int) -> tuple:
    gmm = GaussianMixture(n_components=k, covariance_type="full",
                          random_state=42, n_init=10)
    gmm.fit(X_scaled)
    labels = gmm.predict(X_scaled)
    probs = gmm.predict_proba(X_scaled)
    return labels, probs, gmm


def role_label(row: pd.Series, feat_cols: list) -> str:
    """Human-readable name for a cluster centroid."""
    init = row["initial_fraction"]
    ctx  = row["context_entropy"]
    nxt  = row["next_entropy"]
    prv  = row["prev_entropy"]
    asym = row["asymmetry"]
    freq = row["log_freq"]

    if init > 0.35 and ctx > 4.0:
        return "Function / line-initial"
    if asym < -0.5 and nxt < 3.5:
        return "Prefix-frame"
    if asym > 0.5 and prv < 3.5:
        return "Suffix-frame"
    if freq < 1.5:
        return "Rare / hapax-adjacent"
    if ctx > 4.5:
        return "High-entropy content"
    return "General content"


def build_figure(df: pd.DataFrame, labels: np.ndarray, probs: np.ndarray,
                 bics: list, coords_2d: np.ndarray, words_ordered: list,
                 feat_cols: list, k: int, role_names: list) -> go.Figure:

    word_list = df.index.tolist()
    word_to_2d = {w: coords_2d[words_ordered.index(w)]
                  for w in word_list if w in words_ordered}

    umap_x = np.array([word_to_2d[w][0] if w in word_to_2d else np.nan for w in word_list])
    umap_y = np.array([word_to_2d[w][1] if w in word_to_2d else np.nan for w in word_list])

    colors = [ROLE_COLORS[l % len(ROLE_COLORS)] for l in labels]
    role_label_list = [role_names[l] for l in labels]

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "UMAP position colored by GMM role",
            "Initial fraction vs Context entropy",
            "BIC score by K (lower = better)",
            "Next entropy vs Prev entropy (asymmetry)",
            "log(freq) vs Context entropy",
            "Role cluster summary",
        ],
        specs=[[{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
               [{"type": "xy"}, {"type": "xy"}, {"type": "table"}]],
        vertical_spacing=0.16,
        horizontal_spacing=0.08,
    )

    # ── UMAP scatter ────────────────────────────────────────────────────────
    for role_id in range(k):
        mask = labels == role_id
        hover = [f"{w}<br>role: {role_names[role_id]}<br>p={probs[i,role_id]:.2f}"
                 for i, w in enumerate(word_list) if mask[i]]
        fig.add_trace(go.Scatter(
            x=umap_x[mask], y=umap_y[mask],
            mode="markers",
            name=role_names[role_id],
            marker=dict(color=ROLE_COLORS[role_id % len(ROLE_COLORS)],
                        size=4, opacity=0.7),
            text=hover,
            hovertemplate="%{text}<extra></extra>",
            legendgroup=str(role_id),
        ), row=1, col=1)

    # ── initial_fraction vs context_entropy ─────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["initial_fraction"].values, y=df["context_entropy"].values,
        mode="markers",
        marker=dict(color=[ROLE_COLORS[l % len(ROLE_COLORS)] for l in labels],
                    size=4, opacity=0.6),
        text=[f"{w} ({role_label_list[i]})" for i, w in enumerate(word_list)],
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ), row=1, col=2)

    # ── BIC curve ────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=list(K_RANGE), y=bics,
        mode="lines+markers",
        marker=dict(color="#1565c0", size=7),
        line=dict(color="#1565c0"),
        showlegend=False,
    ), row=1, col=3)
    fig.add_vline(x=k, line_dash="dash", line_color="#e53935", row=1, col=3)

    # ── next vs prev entropy ─────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["prev_entropy"].values, y=df["next_entropy"].values,
        mode="markers",
        marker=dict(color=[ROLE_COLORS[l % len(ROLE_COLORS)] for l in labels],
                    size=4, opacity=0.6),
        text=[f"{w}<br>asym={df['asymmetry'].iloc[i]:+.2f}" for i, w in enumerate(word_list)],
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ), row=2, col=1)
    # diagonal reference line
    lim = max(df["prev_entropy"].max(), df["next_entropy"].max())
    fig.add_trace(go.Scatter(
        x=[0, lim], y=[0, lim], mode="lines",
        line=dict(color="#aaa", dash="dot"), showlegend=False,
    ), row=2, col=1)

    # ── log_freq vs context_entropy ──────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["log_freq"].values, y=df["context_entropy"].values,
        mode="markers",
        marker=dict(color=[ROLE_COLORS[l % len(ROLE_COLORS)] for l in labels],
                    size=4, opacity=0.6),
        text=[f"{w}" for w in word_list],
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ), row=2, col=2)

    # ── summary table ────────────────────────────────────────────────────────
    cluster_stats = []
    for role_id in range(k):
        mask = labels == role_id
        sub = df[mask]
        top5 = (sub["frequency"].nlargest(5).index.tolist())
        cluster_stats.append({
            "Role": role_names[role_id],
            "N": int(mask.sum()),
            "mean init%": f"{sub['initial_fraction'].mean():.1%}",
            "mean ctx-H": f"{sub['context_entropy'].mean():.2f}",
            "mean asym": f"{sub['asymmetry'].mean():+.2f}",
            "top words": ", ".join(top5),
        })
    cdf = pd.DataFrame(cluster_stats)
    fig.add_trace(go.Table(
        header=dict(values=list(cdf.columns),
                    fill_color="#263238", font_color="white", align="left"),
        cells=dict(values=[cdf[c].tolist() for c in cdf.columns],
                   fill_color=[["#f5f5f5", "#fff"] * (k // 2 + 1)],
                   align="left", font_size=11),
    ), row=2, col=3)

    fig.update_layout(
        title=f"Word functional role profiling — GMM K={k} (BIC-selected)",
        width=1400, height=800,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=40),
        legend=dict(orientation="v", x=1.01, y=1.0, font_size=11),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eee")
    fig.update_yaxes(showgrid=True, gridcolor="#eee")
    fig.update_xaxes(showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_xaxes(title_text="K (components)", row=1, col=3)
    fig.update_yaxes(title_text="BIC", row=1, col=3)
    fig.update_xaxes(title_text="prev entropy", row=2, col=1)
    fig.update_yaxes(title_text="next entropy", row=2, col=1)
    fig.update_xaxes(title_text="log(freq)", row=2, col=2)
    fig.update_yaxes(title_text="context entropy", row=2, col=2)
    fig.update_xaxes(title_text="initial fraction", row=1, col=2)
    fig.update_yaxes(title_text="context entropy", row=1, col=2)
    return fig


def main():
    print("Loading data…")
    stats, coords_2d, words_ordered = load()

    print("Building feature matrix…")
    X, feat_df, feat_cols = build_features(stats)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Selecting K via BIC…")
    k, bics = select_k(X_scaled)
    print(f"  Best K = {k}")

    print("Fitting final GMM…")
    labels, probs, gmm = fit_gmm(X_scaled, k)

    # build role names from cluster centroids in original feature space
    centroids_scaled = gmm.means_
    centroids = scaler.inverse_transform(centroids_scaled)
    centroid_df = pd.DataFrame(centroids,
                               columns=["log_freq", "initial_fraction",
                                        "context_entropy", "next_entropy",
                                        "prev_entropy", "asymmetry"])
    role_names = []
    seen: dict[str, int] = {}
    for _, row in centroid_df.iterrows():
        name = role_label(row, feat_cols)
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name} {seen[name]}"
        role_names.append(name)

    # attach labels to words
    feat_df = feat_df.copy()
    feat_df["role_id"]   = labels
    feat_df["role_name"] = [role_names[l] for l in labels]
    feat_df["role_prob"] = [float(probs[i, l]) for i, l in enumerate(labels)]

    # save
    out_csv = DATA / "word_roles.csv"
    feat_df.reset_index()[["word", "role_id", "role_name", "role_prob",
                            "initial_fraction", "context_entropy",
                            "next_entropy", "prev_entropy", "asymmetry",
                            "log_freq"]].to_csv(out_csv, index=False)
    print(f"  Saved → {out_csv}")

    print("Role cluster summary:")
    for role_id in range(k):
        mask = labels == role_id
        sub = feat_df[mask]
        top5 = sub["frequency"].nlargest(5).index.tolist()
        print(f"  [{role_id}] {role_names[role_id]:<30}  N={mask.sum():>4}  "
              f"init%={sub['initial_fraction'].mean():.1%}  "
              f"ctxH={sub['context_entropy'].mean():.2f}  "
              f"top: {', '.join(top5)}")

    print("Building figure…")
    fig = build_figure(feat_df, labels, probs, bics, coords_2d,
                       words_ordered, feat_cols, k, role_names)
    out = "word_roles.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
