"""
Generate a summary HTML dashboard for the Voynich Embedding Pipeline.

Reads all data files and produces a single-page HTML report with:
  - Corpus statistics
  - Key findings (top words, section sizes, function-word candidates)
  - Links to all generated HTML visualizations
  - Embedding quality: section separation (silhouette score)

Usage:  python3 report.py
Output: report.html
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import date

DATA = Path("data")

VISUALIZATIONS = [
    ("voynich_embeddings.html",   "Word embedding scatter",        "7 coloring modes, UMAP 2D"),
    ("similarity_matrix.html",    "Similarity matrix",             "Pairwise cosine sim, hierarchically clustered"),
    ("nn_graph.html",             "Nearest-neighbour graph",       "Top-200 words, 4-NN edges in 64d space"),
    ("bigrams_heatmap.html",      "Bigram heatmap",                "Top prefix × top suffix pairs"),
    ("bigrams_network.html",      "Bigram network",                "Force-directed bigram co-occurrence graph"),
    ("folio_embeddings.html",     "Folio embeddings",              "Per-folio mean-pooled embeddings, UMAP 2D"),
    ("section_vocab.html",        "Section-distinctive vocabulary","TF-IDF-style heatmap, sections × words"),
    ("vocab_drift.html",          "Vocabulary drift",              "Word frequency across folio windows"),
    ("pmi_heatmap.html",          "NPMI heatmap",                  "Normalized PMI for top-40 words"),
    ("word_families.html",        "Morphological word families",   "FastText clustering treemap"),
    ("function_words.html",       "Function-word scatter",         "Initial fraction vs context entropy"),
    ("entropy_scatter.html",      "Directional entropy scatter",   "prev-entropy vs next-entropy asymmetry"),
    ("char_ngrams.html",          "Character n-gram analysis",     "EVA bigram transition matrix + log-odds surprise"),
    ("line_structure.html",       "Line structure analysis",       "First/last words, length distribution, section comparison"),
    ("positional_bigrams.html",   "Positional bigrams",            "G² enrichment of word bigrams by line zone (begin/mid/end)"),
    ("cooccurrence_network.html", "Co-occurrence network",         "Word co-occurrence graph, window=3, greedy community detection"),
    ("hapax_analysis.html",       "Hapax & Zipf analysis",         "Zipf/Heap law fit, hapax ratio by section, frequency tiers"),
    ("word_length_profile.html",  "Word-length profile",           "Length by section/position, folio trend, char-type composition"),
    ("hmm_states.html",           "HMM latent states",             "Unsupervised Baum-Welch HMM, K=6 POS-like states on UMAP"),
    ("voynich_3d.html",           "3D embedding scatter",          "UMAP 3D — section / frequency / prefix / HMM coloring"),
    ("word_transition.html",      "Word transition network",       "Directed P(B|A) graph, top-120 words, spring layout"),
    ("cluster_purity.html",       "Cluster purity analysis",       "ARI/NMI of KMeans vs section/HMM/prefix/length labels"),
    ("context_profile.html",      "Context profile heatmap",       "Left/right conditional context probabilities for top-40 words"),
    ("folio_drift.html",          "Folio semantic trajectory",     "PCA 2D of per-folio mean embeddings — semantic drift across folios"),
    ("morpheme_inventory.html",   "Morpheme inventory",            "EVA morpheme candidates via char n-gram log-odds segmentation"),
    ("section_distance.html",     "Section distance matrix",       "Pairwise section distances: embedding cosine, Jaccard, KL divergence"),
    ("word_roles.html",           "Word role profiling",           "GMM functional role clustering on distributional stats (BIC-selected K)"),
    ("phonotactics.html",         "EVA phonotactics",              "Positional char bias, trigram log-odds, bigram transitions, CV-shape templates"),
    ("line_entropy.html",         "Line-level entropy",            "Slot entropy, adjacent Jaccard (2.79× random), repetition rate, first-word PMI"),
    ("line_clusters.html",        "Line embedding clusters",       "Mean-pooled line embeddings, UMAP+KMeans K=7 section recovery (NMI=0.222)"),
    ("lm_perplexity.html",        "Bigram LM perplexity",          "Kneser-Ney bigram LM — most/least typical lines, per-section surprise"),
    ("embed_stability.html",      "Embedding stability",           "Bootstrap stability: 15 w2v runs, K=10 neighbor Jaccard across seeds"),
    ("cross_section.html",        "Cross-section word borrowing",  "Chi² exclusivity, TF-IDF distinctiveness, vocabulary overlap, border words"),
    ("folio_richness.html",       "Folio vocabulary richness",     "TTR, MSTTR-50, hapax rate, entropy, Yule's K across 182 folios"),
    ("line_similarity.html",      "Near-duplicate line detection", "448 near-dup pairs (336 cross-folio); 40 exact copy formulas identified"),
    ("paradigm_finder.html",      "Morphological paradigms",       "Suffix/prefix substitution groups; embedding offset consistency + analogy accuracy"),
    ("semantic_fields.html",      "Semantic field dendrogram",     "Ward hierarchical clustering of top-200 words, K=12 flat clusters + UMAP"),
    ("entropy_rate.html",         "Block entropy rate",            "H(n) for n=1..5; h(4)≈0.009 bits — Voynich sequences nearly deterministic at 4-word scale"),
    ("changepoint.html",          "Folio change-point detection",  "Sliding-window MMD + CUSUM; top shift at f11r (Stars→Herbal, MMD=0.498)"),
    ("topic_model.html",          "NMF topic model (K=8)",         "Word×line TF-IDF NMF; 9-panel: topic words, mixture heatmap, section alignment, co-occurrence"),
    ("char_position_entropy.html","Character position entropy",    "Per-slot Shannon entropy of EVA characters; positional constraints within Voynich words"),
    ("sif_embeddings.html",       "SIF line embeddings",           "Smooth Inverse Frequency weighted line vectors + PC removal; UMAP, cosine dist comparison vs mean-pool"),
    ("word_sequence_model.html",  "Word sequence model",           "Successor entropy, PMI bigrams, boundary-zone constraints, per-section bigram Jaccard"),
    ("word_burstiness.html",      "Word burstiness",               "Goh-Barabasi B=(σ-μ)/(σ+μ); cthy most bursty (B=0.61); memory coefficient M"),
    ("affix_entropy.html",        "Affix continuation entropy",    "Trie-based EVA word structure; prefix/suffix H curves; rc/ts/lc H=0 confirms EVA digraphs"),
    ("folio_similarity_matrix.html","Folio similarity matrix",      "Pairwise SIF cosine; same-sec mean=0.152 vs cross-sec=-0.142; Ward-clustered heatmap"),
    ("zipf_analysis.html",         "Zipf / power-law analysis",    "MLE α=1.837 (Clauset 2009); Mandelbrot fit; Heaps β=0.760; 68.5% hapax rate"),
    ("prefix_suffix_matrix.html",  "Prefix×suffix matrix",         "2-char prefix×suffix PMI heatmap; ai+in most frequent (PMI=2.09, freq=470)"),
    ("line_position_words.html",   "Line-position word analysis",  "G² slot affinity; Jaccard=0.000 initial∩final lexicons completely disjoint; -am words line-final"),
    ("cv_skeleton.html",           "CV skeleton analysis",         "EVA consonant/vowel patterns; corpus V-fraction=0.456; CCVCV most frequent pattern"),
    ("word_network_centrality.html","Word network centrality",     "Co-occurrence graph (254 nodes, 4471 edges); 3 Louvain communities; daiin highest PageRank"),
    ("ppmi_vectors.html",           "PPMI distributional vectors", "PPMI+SVD(d=50) vs word2vec; mean neighbour Jaccard=0.128; pairwise cosine correlation shown"),
    ("context_asymmetry.html",      "Left-right context asymmetry","A=H_left−H_right; dshedy/pol H_left=0 (single predecessor); ary H_right=0 (single successor)"),
    ("surprisal_map.html",          "Bigram surprisal map",        "KN LM; Balneological highest S=6.14 bits; Zodiac lowest S=5.20; per-folio trajectory"),
]


def silhouette_subsample(vecs: np.ndarray, labels: np.ndarray,
                         max_n: int = 800) -> float:
    """Fast approximate silhouette on a random subsample."""
    from sklearn.metrics import silhouette_score
    n = len(vecs)
    if n > max_n:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, max_n, replace=False)
        vecs, labels = vecs[idx], labels[idx]
    # need at least 2 classes with ≥1 sample each
    if len(set(labels)) < 2:
        return float("nan")
    # cosine distance = 1 − cosine_similarity for normalised vectors
    return silhouette_score(vecs, labels, metric="cosine")


def load_all():
    with open(DATA / "vocab.json") as f:
        vocab = json.load(f)
    words_ordered = [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]

    stats   = pd.read_csv(DATA / "word_stats.csv").set_index("word")
    meta    = pd.read_csv(DATA / "metadata.csv")
    emb     = np.load(DATA / "embeddings.npy").astype(np.float32)
    norms   = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed  = emb / norms

    ft_path = DATA / "embeddings_ft.npy"
    normed_ft = None
    if ft_path.exists():
        ft = np.load(ft_path).astype(np.float32)
        ft_norms = np.linalg.norm(ft, axis=1, keepdims=True)
        ft_norms[ft_norms == 0] = 1.0
        normed_ft = ft / ft_norms

    pmi_path = DATA / "pmi.csv"
    pmi_df = pd.read_csv(pmi_path) if pmi_path.exists() else None

    fam_path = DATA / "word_families.csv"
    fam_df = pd.read_csv(fam_path) if fam_path.exists() else None

    return (words_ordered, vocab, stats, meta, normed, normed_ft,
            pmi_df, fam_df)


def section_silhouette(normed: np.ndarray, words: list, stats: pd.DataFrame):
    sec_map = stats["primary_section"].to_dict()
    sections = [sec_map.get(w, "Unknown") for w in words]
    unique = sorted(set(sections))
    label_idx = {s: i for i, s in enumerate(unique)}
    labels = np.array([label_idx[s] for s in sections])
    score = silhouette_subsample(normed, labels)
    return score, unique


def html_table(rows: list[tuple], headers: list[str]) -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = ""
    for row in rows:
        td = "".join(f"<td>{c}</td>" for c in row)
        trs += f"<tr>{td}</tr>\n"
    return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def generate_html(data) -> str:
    (words, vocab, stats, meta, normed, normed_ft, pmi_df, fam_df) = data

    # ── corpus stats ──────────────────────────────────────────────────────────
    n_tokens   = len(meta)
    n_types    = len(vocab)
    n_sents    = meta["line_idx"].nunique()
    n_folios   = meta["folio"].nunique()
    n_sections = meta["section"].nunique()
    ttr        = n_types / n_tokens

    # section sizes
    sec_counts = meta.groupby("section").size().sort_values(ascending=False)

    # ── embedding quality ─────────────────────────────────────────────────────
    sil_w2v, sec_labels = section_silhouette(normed, words, stats)
    sil_ft = float("nan")
    if normed_ft is not None:
        sil_ft, _ = section_silhouette(normed_ft, words, stats)

    # ── top words ─────────────────────────────────────────────────────────────
    top10 = stats.nlargest(10, "frequency")[
        ["frequency", "primary_section", "initial_fraction",
         "context_entropy", "next_entropy", "prev_entropy"]
    ]
    top10_rows = [
        (w,
         int(r.frequency),
         r.primary_section,
         f"{r.initial_fraction:.1%}",
         f"{r.context_entropy:.2f}",
         f"{r.next_entropy:.2f}",
         f"{r.prev_entropy:.2f}")
        for w, r in top10.iterrows()
    ]

    # ── function word candidates ──────────────────────────────────────────────
    fw = stats[stats["frequency"] >= 20].copy()
    x_mid = fw["initial_fraction"].median()
    y_mid = fw["context_entropy"].median()
    fcands = fw[(fw["initial_fraction"] > x_mid) & (fw["context_entropy"] > y_mid)]
    fcands = fcands.nlargest(8, "initial_fraction")
    fw_rows = [
        (w, int(r.frequency), f"{r.initial_fraction:.1%}",
         f"{r.context_entropy:.2f}", r.primary_section)
        for w, r in fcands.iterrows()
    ]

    # ── prefix-frame words ────────────────────────────────────────────────────
    fw["asymmetry"] = fw["next_entropy"] - fw["prev_entropy"]
    prefix_frame = fw.nsmallest(8, "asymmetry")
    pf_rows = [
        (w, int(r.frequency), f"{r.next_entropy:.2f}",
         f"{r.prev_entropy:.2f}", f"{r.asymmetry:+.2f}")
        for w, r in prefix_frame.iterrows()
    ]

    # ── top PMI collocations ──────────────────────────────────────────────────
    pmi_rows: list[tuple] = []
    if pmi_df is not None:
        strong = pmi_df[pmi_df["count"] >= 5].nlargest(10, "npmi")
        for _, row in strong.iterrows():
            s1 = stats.loc[row.w1, "primary_section"] if row.w1 in stats.index else "?"
            pmi_rows.append((row.w1, row.w2, f"{row.npmi:.3f}", int(row["count"]), s1))

    # ── word families summary ─────────────────────────────────────────────────
    fam_rows: list[tuple] = []
    if fam_df is not None:
        multi = fam_df[fam_df["family_size"] > 1].copy()
        multi_grp = (
            multi.groupby("family_core")
            .agg(members=("word", "count"),
                 words=("word", lambda x: ", ".join(sorted(x)[:6])))
            .reset_index()
            .nlargest(10, "members")
        )
        for _, r in multi_grp.iterrows():
            fam_rows.append((r.family_core + "*", int(r.members), r.words))

    # ── visualization links ───────────────────────────────────────────────────
    viz_links = ""
    for fname, title, desc in VISUALIZATIONS:
        exists = Path(fname).exists()
        cls    = "" if exists else ' style="opacity:0.4"'
        href   = f'href="{fname}"' if exists else ""
        viz_links += (
            f'<div class="viz-card"{cls}>'
            f'  <a {href} target="_blank"><b>{title}</b></a>'
            f'  <span>{desc}</span>'
            f'</div>\n'
        )

    # ── assemble HTML ─────────────────────────────────────────────────────────
    CSS = """
body{font-family:sans-serif;margin:0;background:#f5f5f5;color:#222}
.hero{background:#263238;color:#fff;padding:28px 36px}
.hero h1{margin:0 0 6px;font-size:22px}
.hero p{margin:0;color:#90a4ae;font-size:14px}
section{background:#fff;margin:20px 36px;padding:20px 24px;border-radius:4px;
        box-shadow:0 1px 3px rgba(0,0,0,.1)}
h2{margin:0 0 14px;font-size:16px;color:#263238;border-bottom:2px solid #e0e0e0;
   padding-bottom:6px}
.stat-grid{display:flex;flex-wrap:wrap;gap:16px;margin-bottom:4px}
.stat{background:#e8f5e9;border-radius:4px;padding:10px 18px;min-width:110px}
.stat b{display:block;font-size:22px;color:#2e7d32}
.stat span{font-size:12px;color:#555}
.quality{background:#e3f2fd;border-radius:4px;padding:10px 18px;min-width:140px}
.quality b{display:block;font-size:22px;color:#1565c0}
table{border-collapse:collapse;width:100%;font-size:13px}
th{background:#eceff1;text-align:left;padding:6px 10px;font-weight:600}
td{padding:5px 10px;border-bottom:1px solid #f0f0f0}
tr:hover td{background:#fafafa}
.viz-grid{display:flex;flex-wrap:wrap;gap:12px}
.viz-card{background:#f9f9f9;border:1px solid #e0e0e0;border-radius:4px;
          padding:10px 14px;width:280px}
.viz-card a{color:#1565c0;text-decoration:none;display:block;margin-bottom:4px}
.viz-card a:hover{text-decoration:underline}
.viz-card span{font-size:12px;color:#777}
.note{font-size:12px;color:#888;margin-top:12px}
"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8">
<title>Voynich Embedding Pipeline — Report</title>
<style>{CSS}</style></head>
<body>
<div class="hero">
  <h1>Voynich Manuscript · Embedding Pipeline Report</h1>
  <p>Generated {date.today().isoformat()} &nbsp;·&nbsp;
     word2vec + FastText · 64d → UMAP / t-SNE &nbsp;·&nbsp;
     {n_types:,} word types · {n_tokens:,} tokens</p>
</div>

<section>
<h2>Corpus statistics</h2>
<div class="stat-grid">
  <div class="stat"><b>{n_tokens:,}</b><span>total tokens</span></div>
  <div class="stat"><b>{n_types:,}</b><span>unique word types</span></div>
  <div class="stat"><b>{n_sents:,}</b><span>lines</span></div>
  <div class="stat"><b>{n_folios}</b><span>folios</span></div>
  <div class="stat"><b>{n_sections}</b><span>sections</span></div>
  <div class="stat"><b>{ttr:.3f}</b><span>type/token ratio</span></div>
</div>
<p class="note">Section sizes: {" · ".join(f"{s} {c:,}" for s, c in sec_counts.items())}</p>
</section>

<section>
<h2>Embedding quality — section separation (silhouette score)</h2>
<div class="stat-grid">
  <div class="quality"><b>{sil_w2v:.3f}</b><span>word2vec (cosine)</span></div>
  <div class="quality"><b>{sil_ft:.3f}</b><span>FastText (cosine)</span></div>
</div>
<p class="note">Silhouette score ∈ [–1, 1]. Higher = sections more separated in 64-d embedding space.</p>
</section>

<section>
<h2>Top 10 most frequent words</h2>
{html_table(top10_rows,
    ["Word","Freq","Section","Initial%","Ctx entropy","Next entropy","Prev entropy"])}
</section>

<section>
<h2>Function-word candidates (high line-initial rate + high context entropy)</h2>
{html_table(fw_rows, ["Word","Freq","Initial%","Context entropy","Section"])}
<p class="note">
  High initial fraction = often starts a line (grammatical role?).
  High context entropy = appears in many different contexts.
</p>
</section>

<section>
<h2>Prefix-frame words — constrained successors (prev entropy &gt;&gt; next entropy)</h2>
{html_table(pf_rows, ["Word","Freq","Next entropy","Prev entropy","Asymmetry"])}
<p class="note">
  Low next entropy = almost always followed by the same word(s).
  These may act as frame-words that introduce specific fixed expressions.
</p>
</section>

<section>
<h2>Top PMI collocations (adjacent words, count ≥ 5)</h2>
{html_table(pmi_rows, ["Word 1","Word 2","NPMI","Count","Section"])}
</section>

<section>
<h2>Top morphological word families (FastText, threshold 0.85)</h2>
{html_table(fam_rows, ["Family core","Members","Top members"])}
</section>

<section>
<h2>Visualizations</h2>
<div class="viz-grid">{viz_links}</div>
<p class="note">Greyed-out links have not been generated yet.
  Run the corresponding <code>make</code> target to create them.</p>
</section>

</body></html>"""
    return html


def main():
    print("Loading data…")
    data = load_all()
    print("Generating report…")
    html = generate_html(data)
    out = "report.html"
    Path(out).write_text(html, encoding="utf-8")
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
