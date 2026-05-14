"""
Word co-occurrence network with community detection.

Builds a weighted undirected graph where nodes are Voynich words (min_freq)
and edges are co-occurrence counts within a sliding window.  Communities
are found via greedy modularity maximisation (networkx).

Outputs:
  - cooccurrence_network.html  — force-layout Plotly graph, nodes coloured by
    community, sized by frequency, labelled for high-degree nodes
  - data/word_communities.csv  — word, community_id, degree, frequency, section

Usage:  python3 cooccurrence_network.py [--window N] [--min-freq N] [--top N]
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities
import plotly.graph_objects as go
import plotly.offline as offline

DATA = Path("data")

COMMUNITY_PALETTE = [
    "#e53935", "#8e24aa", "#1e88e5", "#00897b",
    "#43a047", "#fb8c00", "#6d4c41", "#757575",
    "#f06292", "#26c6da", "#d4e157", "#ab47bc",
    "#ef5350", "#29b6f6", "#66bb6a", "#ffa726",
]


def load(min_freq: int):
    with open(DATA / "sentences.json") as f:
        sents = json.load(f)
    stats = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    freq_map = stats["frequency"].to_dict()
    sec_map  = stats["primary_section"].to_dict()
    vocab = {w for w, f in freq_map.items() if f >= min_freq}
    return sents, freq_map, sec_map, vocab


def build_graph(sents: list, vocab: set, freq_map: dict,
                window: int, top_n: int) -> nx.Graph:
    # count co-occurrences
    cooc: Counter = Counter()
    for sent in sents:
        filtered = [w for w in sent if w in vocab]
        for i, w1 in enumerate(filtered):
            for j in range(i + 1, min(i + window + 1, len(filtered))):
                w2 = filtered[j]
                if w1 != w2:
                    key = tuple(sorted([w1, w2]))
                    cooc[key] += 1

    # keep top_n words by frequency to avoid clutter
    top_words = sorted(vocab, key=lambda w: -freq_map.get(w, 0))[:top_n]
    top_set = set(top_words)

    G = nx.Graph()
    for w in top_words:
        G.add_node(w, freq=freq_map.get(w, 0))

    for (w1, w2), cnt in cooc.items():
        if w1 in top_set and w2 in top_set and cnt >= 3:
            G.add_edge(w1, w2, weight=cnt)

    # remove isolates
    isolates = list(nx.isolates(G))
    G.remove_nodes_from(isolates)
    return G


def detect_communities(G: nx.Graph) -> dict[str, int]:
    communities = list(greedy_modularity_communities(G, weight="weight"))
    node_comm: dict[str, int] = {}
    for cid, comm in enumerate(communities):
        for node in comm:
            node_comm[node] = cid
    return node_comm


def layout(G: nx.Graph, seed: int = 42) -> dict[str, tuple]:
    return nx.spring_layout(G, weight="weight", seed=seed, k=1.2)


def build_figure(G: nx.Graph, pos: dict, node_comm: dict,
                 freq_map: dict, sec_map: dict) -> go.Figure:
    # edges
    edge_x, edge_y = [], []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
        w = data.get("weight", 1)
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode="lines",
        line=dict(color="#d0d0d0", width=0.5),
        hoverinfo="skip",
        showlegend=False,
    )

    # nodes grouped by community
    n_comm = max(node_comm.values()) + 1 if node_comm else 1
    traces = [edge_trace]

    max_freq = max(freq_map.get(n, 1) for n in G.nodes())
    degree_map = dict(G.degree())
    max_deg = max(degree_map.values()) if degree_map else 1

    for cid in range(n_comm):
        nodes = [n for n, c in node_comm.items() if c == cid and n in G]
        if not nodes:
            continue
        color = COMMUNITY_PALETTE[cid % len(COMMUNITY_PALETTE)]
        xs = [pos[n][0] for n in nodes]
        ys = [pos[n][1] for n in nodes]
        sizes = [8 + 22 * (freq_map.get(n, 1) / max_freq) for n in nodes]
        labels = [n if degree_map.get(n, 0) >= max_deg * 0.3 else "" for n in nodes]
        hover = [
            f"<b>{n}</b><br>"
            f"community: {cid}<br>"
            f"degree: {degree_map.get(n,0)}<br>"
            f"freq: {int(freq_map.get(n,0))}<br>"
            f"section: {sec_map.get(n,'?')}"
            for n in nodes
        ]
        traces.append(go.Scatter(
            x=xs, y=ys,
            mode="markers+text",
            name=f"Community {cid}",
            marker=dict(color=color, size=sizes,
                        line=dict(width=0.8, color="white")),
            text=labels,
            textfont=dict(size=7, color="rgba(20,20,20,0.65)"),
            textposition="top center",
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=(f"Voynich word co-occurrence network — "
               f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
               f"{n_comm} communities"),
        showlegend=True,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=1200, height=900,
        margin=dict(l=20, r=20, t=80, b=20),
    )
    return fig


def print_summary(G: nx.Graph, node_comm: dict, freq_map: dict, sec_map: dict):
    n_comm = max(node_comm.values()) + 1 if node_comm else 0
    print(f"\nGraph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Communities: {n_comm}")
    print(f"Modularity: {nx.community.modularity(G, greedy_modularity_communities(G, weight='weight')):.4f}")

    degree_map = dict(G.degree())
    by_comm: defaultdict = defaultdict(list)
    for n, c in node_comm.items():
        if n in G:
            by_comm[c].append(n)

    for cid in sorted(by_comm):
        nodes = sorted(by_comm[cid], key=lambda n: -freq_map.get(n, 0))
        secs = Counter(sec_map.get(n, "?") for n in nodes)
        top_sec = secs.most_common(1)[0][0]
        top5 = nodes[:8]
        print(f"  C{cid:02d} ({len(nodes):3d} words, dominant={top_sec}): "
              f"{', '.join(top5)}")


def main():
    window   = 3
    min_freq = 10
    top_n    = 200
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--window"   and i + 1 < len(args): window   = int(args[i+1])
        if a == "--min-freq" and i + 1 < len(args): min_freq = int(args[i+1])
        if a == "--top"      and i + 1 < len(args): top_n    = int(args[i+1])

    print(f"Loading (min_freq={min_freq})…")
    sents, freq_map, sec_map, vocab = load(min_freq)
    print(f"  {len(vocab)} eligible words")

    print(f"Building co-occurrence graph (window={window}, top={top_n})…")
    G = build_graph(sents, vocab, freq_map, window, top_n)
    print(f"  {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("Detecting communities…")
    node_comm = detect_communities(G)

    print_summary(G, node_comm, freq_map, sec_map)

    # save CSV
    rows = []
    degree_map = dict(G.degree())
    for n, cid in node_comm.items():
        rows.append({
            "word":         n,
            "community_id": cid,
            "degree":       degree_map.get(n, 0),
            "frequency":    int(freq_map.get(n, 0)),
            "section":      sec_map.get(n, "?"),
        })
    df = pd.DataFrame(rows).sort_values(["community_id", "degree"], ascending=[True, False])
    df.to_csv(DATA / "word_communities.csv", index=False)
    print(f"\nSaved data/word_communities.csv ({len(df)} rows)")

    print("Computing layout…")
    pos = layout(G)

    print("Building figure…")
    fig = build_figure(G, pos, node_comm, freq_map, sec_map)
    out = "cooccurrence_network.html"
    offline.plot(fig, filename=out, auto_open=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
