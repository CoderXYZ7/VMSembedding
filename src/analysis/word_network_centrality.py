"""
Word co-occurrence network centrality for the Voynich Manuscript.

Builds a weighted undirected co-occurrence graph (window=5) for words with
min_freq ≥ MIN_FREQ, then computes:

  1. Degree centrality: how many distinct words co-occur with each word?
  2. Weighted degree (strength): sum of co-occurrence weights
  3. PageRank: which words are "authorities" in the network?
  4. Betweenness centrality: which words bridge different network regions?
  5. Clustering coefficient: do each word's neighbours also co-occur with
     each other? (Low = bridging; High = clique member)
  6. Louvain community detection on the full graph

Visualisations:
  - Force-layout scatter of top-200 words coloured by community
  - Centrality comparison: degree vs PageRank vs betweenness
  - Centrality vs frequency scatter (are hubs just high-frequency?)
  - Per-community top words table
  - Community-community edge weight heatmap

Output: word_network_centrality.html   data/word_centrality.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
import networkx as nx
import community as community_louvain
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as offline

DATA      = Path("data")
WINDOW    = 5
MIN_FREQ  = 20    # minimum word frequency to include as a node
MIN_COOC  = 3     # minimum co-occurrence count for an edge
TOP_NODES = 200   # nodes to show in force-layout
COMMUNITY_PALETTE = [
    "#e53935","#8e24aa","#1e88e5","#00897b","#43a047","#fb8c00",
    "#6d4c41","#757575","#f06292","#26c6da","#d4e157","#ab47bc",
    "#ef5350","#29b6f6","#66bb6a","#ffa726","#ec407a","#7e57c2",
]


def load():
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    return sents


def build_graph(sents: list, min_freq: int, window: int,
                min_cooc: int) -> nx.Graph:
    """Build weighted undirected co-occurrence graph."""
    freq = Counter(w for sent in sents for w in sent)
    vocab = {w for w, c in freq.items() if c >= min_freq}

    cooc: Counter = Counter()
    for sent in sents:
        words = [w for w in sent if w in vocab]
        for i, a in enumerate(words):
            for b in words[i+1: i+1+window]:
                if a != b:
                    pair = tuple(sorted([a, b]))
                    cooc[pair] += 1

    G = nx.Graph()
    for w, c in freq.items():
        if w in vocab:
            G.add_node(w, freq=c)
    for (a, b), w in cooc.items():
        if w >= min_cooc:
            G.add_edge(a, b, weight=w)

    return G


def compute_centralities(G: nx.Graph) -> pd.DataFrame:
    print(f"  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    deg   = nx.degree_centrality(G)
    wdeg  = {n: sum(d["weight"] for _, _, d in G.edges(n, data=True))
             for n in G.nodes()}
    pr    = nx.pagerank(G, weight="weight", max_iter=500, alpha=0.85)
    cc    = nx.clustering(G, weight="weight")

    # betweenness on largest component only (can be slow on full graph)
    lcc = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    bet = nx.betweenness_centrality(lcc, normalized=True, weight="weight",
                                    k=min(200, lcc.number_of_nodes()))
    # fill missing nodes with 0
    bet = {n: bet.get(n, 0.0) for n in G.nodes()}

    rows = []
    for n in G.nodes():
        rows.append({
            "word":        n,
            "frequency":   G.nodes[n]["freq"],
            "degree":      G.degree(n),
            "degree_cent": deg[n],
            "strength":    wdeg[n],
            "pagerank":    pr[n],
            "betweenness": bet[n],
            "clustering":  cc[n],
        })
    return pd.DataFrame(rows)


def louvain_communities(G: nx.Graph) -> dict[str, int]:
    """Returns {word: community_id}."""
    return community_louvain.best_partition(G, weight="weight",
                                            random_state=42)


def force_layout(G: nx.Graph, top_n: int) -> dict[str, tuple[float, float]]:
    """Spring layout on the top-N highest-degree nodes."""
    top = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)[:top_n]
    sub = G.subgraph(top)
    pos = nx.spring_layout(sub, seed=42, k=0.3, iterations=80,
                           weight="weight")
    return pos


def build_figure(df: pd.DataFrame, G: nx.Graph,
                 comm: dict[str, int], pos: dict) -> go.Figure:

    comm_ids = sorted(set(comm.values()))

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Word network: force layout coloured by Louvain community",
            "Centrality comparison: PageRank vs betweenness (top-200)",
            "Degree vs frequency (are hubs just high-frequency?)",
            "Clustering coefficient distribution",
            "Per-community top-10 words (PageRank)",
            "Community-community edge weight heatmap",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
        specs=[
            [{"type": "xy"},    {"type": "xy"}],
            [{"type": "xy"},    {"type": "xy"}],
            [{"type": "table"}, {"type": "xy"}],
        ],
    )

    # ── force layout ─────────────────────────────────────────────────────────
    # edges first (thin)
    pos_nodes = set(pos.keys())
    for u, v, d in G.edges(data=True):
        if u in pos_nodes and v in pos_nodes:
            x0, y0 = pos[u]; x1, y1 = pos[v]
            fig.add_trace(go.Scatter(
                x=[x0, x1, None], y=[y0, y1, None],
                mode="lines",
                line=dict(color="#cccccc", width=0.5),
                showlegend=False, hoverinfo="skip",
            ), row=1, col=1)
    # nodes coloured by community
    for cid in comm_ids[:len(COMMUNITY_PALETTE)]:
        words_c = [w for w in pos_nodes if comm.get(w) == cid]
        if not words_c:
            continue
        xs = [pos[w][0] for w in words_c]
        ys = [pos[w][1] for w in words_c]
        freq = [G.nodes[w]["freq"] for w in words_c]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers",
            name=f"C{cid}",
            marker=dict(
                color=COMMUNITY_PALETTE[cid % len(COMMUNITY_PALETTE)],
                size=[max(5, min(18, f ** 0.4)) for f in freq],
                opacity=0.85,
            ),
            text=words_c,
            hovertemplate="%{text}<extra>C" + str(cid) + "</extra>",
        ), row=1, col=1)

    # ── PageRank vs betweenness ───────────────────────────────────────────────
    top200 = df.nlargest(200, "pagerank")
    fig.add_trace(go.Scatter(
        x=top200["pagerank"], y=top200["betweenness"],
        mode="markers",
        text=top200["word"],
        marker=dict(
            color=[COMMUNITY_PALETTE[comm.get(w, 0) % len(COMMUNITY_PALETTE)]
                   for w in top200["word"]],
            size=6, opacity=0.7,
        ),
        showlegend=False,
        hovertemplate="%{text}: PR=%{x:.4f}  bet=%{y:.4f}<extra></extra>",
    ), row=1, col=2)

    # ── degree vs frequency ───────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["frequency"], y=df["degree"],
        mode="markers",
        text=df["word"],
        marker=dict(size=5, color="#1565c0", opacity=0.5),
        showlegend=False,
        hovertemplate="%{text}: freq=%{x}  deg=%{y}<extra></extra>",
    ), row=2, col=1)

    # ── clustering coefficient histogram ─────────────────────────────────────
    cc_vals = df["clustering"].values
    counts, edges = np.histogram(cc_vals, bins=30, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    fig.add_trace(go.Bar(
        x=centers, y=counts,
        marker_color="#6a1b9a",
        showlegend=False,
        hovertemplate="CC=%{x:.2f}: %{y} words<extra></extra>",
    ), row=2, col=2)

    # ── per-community top words table ────────────────────────────────────────
    df["community"] = df["word"].map(comm)
    rows_t, cols_t = [], []
    for cid in comm_ids[:8]:
        top_c = df[df["community"] == cid].nlargest(5, "pagerank")
        cols_t.append(f"C{cid} ({len(df[df['community']==cid])} words)")
        rows_t.append(", ".join(top_c["word"].tolist()))
    fig.add_trace(go.Table(
        header=dict(values=cols_t, fill_color="#263238",
                    font_color="white", align="left", font_size=9),
        cells=dict(values=[rows_t], align="left", font_size=8),
    ), row=3, col=1)

    # ── community–community edge heatmap ─────────────────────────────────────
    n_comm = len(comm_ids[:12])
    c_labels = [f"C{c}" for c in comm_ids[:12]]
    c_map = {c: i for i, c in enumerate(comm_ids[:12])}
    cc_mat = np.zeros((n_comm, n_comm))
    for u, v, d in G.edges(data=True):
        cu = comm.get(u); cv_ = comm.get(v)
        if cu in c_map and cv_ in c_map:
            cc_mat[c_map[cu], c_map[cv_]] += d["weight"]
    np.fill_diagonal(cc_mat, 0)
    fig.add_trace(go.Heatmap(
        z=cc_mat, x=c_labels, y=c_labels,
        colorscale="Oranges",
        colorbar=dict(x=0.97, len=0.28, title="edge wt"),
        hovertemplate="%{y}↔%{x}: %{z:.0f}<extra></extra>",
        showscale=True,
    ), row=3, col=2)

    fig.update_layout(
        title=f"Word co-occurrence network centrality "
              f"(window={WINDOW}, min_freq={MIN_FREQ}, "
              f"{len(comm_ids)} Louvain communities)",
        width=1600, height=1200,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=60, r=20, t=80, b=60),
        legend=dict(orientation="v", x=1.01, font_size=8),
    )
    fig.update_xaxes(showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_xaxes(title_text="PageRank",     row=1, col=2)
    fig.update_yaxes(title_text="betweenness",  row=1, col=2)
    fig.update_xaxes(title_text="frequency",    row=2, col=1)
    fig.update_yaxes(title_text="degree",       row=2, col=1)
    fig.update_xaxes(title_text="clustering coefficient", row=2, col=2)
    fig.update_yaxes(title_text="word count",             row=2, col=2)
    return fig


def main():
    print("Loading data…")
    sents = load()

    print(f"Building co-occurrence graph (window={WINDOW}, "
          f"min_freq={MIN_FREQ}, min_cooc={MIN_COOC})…")
    G = build_graph(sents, MIN_FREQ, WINDOW, MIN_COOC)

    print("Computing centralities…")
    df = compute_centralities(G)

    print("\nTop-10 by PageRank:")
    for _, r in df.nlargest(10, "pagerank").iterrows():
        print(f"  {r['word']:<14} PR={r['pagerank']:.5f}  "
              f"deg={r['degree']}  freq={r['frequency']}")

    print("\nTop-10 by betweenness:")
    for _, r in df.nlargest(10, "betweenness").iterrows():
        print(f"  {r['word']:<14} bet={r['betweenness']:.5f}  "
              f"PR={r['pagerank']:.5f}")

    print("\nLouvain community detection…")
    comm = louvain_communities(G)
    n_comm = len(set(comm.values()))
    print(f"  {n_comm} communities")
    for cid in sorted(set(comm.values())):
        members = [w for w, c in comm.items() if c == cid]
        top5 = sorted(members, key=lambda w: G.nodes[w]["freq"],
                      reverse=True)[:5]
        print(f"  C{cid} ({len(members)} words): {' '.join(top5)}")

    print("\nComputing force layout…")
    pos = force_layout(G, TOP_NODES)

    df["community"] = df["word"].map(comm)
    df.to_csv(DATA / "word_centrality.csv", index=False)
    print(f"Saved → {DATA / 'word_centrality.csv'}")

    print("Building figure…")
    fig = build_figure(df, G, comm, pos)
    out = "word_network_centrality.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
