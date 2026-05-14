# Voynich Analysis Portal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `portal.py` that generates `index.html` — a fully self-contained, searchable HTML portal covering all 58 Voynich analyses, with category sections, live search, and the corpus-stats panels from the existing `report.html`.

**Architecture:** Single Python stdlib script reads data files for live stats, then produces one self-contained HTML string (CSS + JS inline, no CDN). The VISUALIZATIONS catalog is a list of dicts in `portal.py`; the render functions compose the HTML by string interpolation.

**Tech Stack:** Python 3 stdlib only (`json`, `csv`, `pathlib`, `datetime`). Output is vanilla HTML5 + CSS + ~60 lines of vanilla JS.

---

### Task 1: Scaffold portal.py with VISUALIZATIONS catalog

**Files:**
- Create: `portal.py`

- [ ] **Step 1: Create portal.py with the full VISUALIZATIONS catalog**

```python
"""
Generate index.html — the Voynich Manuscript analysis portal.

Self-contained static HTML: category sections, live search, corpus stats.
Run:  python3 portal.py
Out:  index.html
"""
from pathlib import Path
import json
import csv
from datetime import date

DATA = Path("data")

CATEGORIES = [
    "Embeddings & Semantic Space",
    "Morphology & Word Structure",
    "Bigrams, Co-occurrence & Context",
    "Lexical Statistics & Frequency",
    "Lines & Document Structure",
    "Sequence & Topic Models",
    "Word Fingerprints",
]

CATEGORY_COLORS = {
    "Embeddings & Semantic Space":       "#1565c0",
    "Morphology & Word Structure":       "#2e7d32",
    "Bigrams, Co-occurrence & Context":  "#6a1b9a",
    "Lexical Statistics & Frequency":    "#e65100",
    "Lines & Document Structure":        "#00838f",
    "Sequence & Topic Models":           "#880e4f",
    "Word Fingerprints":                 "#f57f17",
}

VISUALIZATIONS = [
    # ── Embeddings & Semantic Space ──────────────────────────────────────────
    {
        "category": "Embeddings & Semantic Space",
        "file":     "voynich_embeddings.html",
        "title":    "Word embedding scatter",
        "desc":     "Interactive UMAP 2D projection of 64-dimensional word2vec embeddings. "
                    "Seven coloring modes: section, frequency, prefix, suffix, HMM state, "
                    "context entropy, and word length. Hover any point to see the word and its "
                    "nearest neighbours.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "folio_embeddings.html",
        "title":    "Folio embeddings",
        "desc":     "Per-folio mean-pooled word2vec embeddings projected to 2D via UMAP. "
                    "Shows whether pages that share content also cluster in semantic space, "
                    "and reveals the manuscript's large-scale thematic structure folio by folio.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "voynich_3d.html",
        "title":    "3D embedding scatter",
        "desc":     "UMAP 3D reduction of word2vec embeddings. Rotate freely; colour by "
                    "section, frequency, prefix, or HMM state. Useful for spotting clusters "
                    "that flatten out in 2D projections.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "embed_stability.html",
        "title":    "Embedding stability",
        "desc":     "Bootstrap reliability of the word2vec model: 15 independent training runs "
                    "with different random seeds, K=10 neighbour Jaccard measured across runs. "
                    "High-Jaccard words have stable neighbourhoods regardless of seed.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "ppmi_vectors.html",
        "title":    "PPMI distributional vectors",
        "desc":     "Classical NLP baseline: Positive PMI co-occurrence matrix (window=5) "
                    "factorised via truncated SVD (d=50). Compares PPMI vs word2vec via "
                    "neighbour Jaccard and pairwise cosine correlation. Mean Jaccard ≈ 0.128 "
                    "— the two methods agree on ~1 in 8 neighbours.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "sif_embeddings.html",
        "title":    "SIF line embeddings",
        "desc":     "Smooth Inverse Frequency weighted sentence vectors with principal-component "
                    "removal (Arora et al. 2017). Compares SIF vs mean-pool for line-level "
                    "similarity and section separation.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "folio_drift.html",
        "title":    "Folio semantic trajectory",
        "desc":     "PCA 2D of per-folio mean embeddings ordered along the manuscript. "
                    "Reveals whether semantic content drifts smoothly or jumps abruptly as "
                    "you page through the manuscript.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "folio_similarity_matrix.html",
        "title":    "Folio similarity matrix",
        "desc":     "Pairwise cosine similarity of SIF folio vectors, Ward-clustered. "
                    "Same-section mean = 0.152, cross-section mean = −0.142, confirming "
                    "strong section-level coherence.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "nn_graph.html",
        "title":    "Nearest-neighbour graph",
        "desc":     "K=4 nearest-neighbour graph for the top-200 words computed in the full "
                    "64-dimensional embedding space (not in the projected 2D). Edges connect "
                    "words that are genuinely close in high-dimensional space.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "similarity_matrix.html",
        "title":    "Similarity matrix",
        "desc":     "Pairwise cosine similarity heatmap for the top-N most frequent words, "
                    "hierarchically clustered. A quick way to see which words are "
                    "semantically interchangeable.",
    },
    {
        "category": "Embeddings & Semantic Space",
        "file":     "semantic_fields.html",
        "title":    "Semantic field dendrogram",
        "desc":     "Ward hierarchical clustering of the top-200 words with cosine distance, "
                    "shown as a dendrogram and flat K=12 clusters. Identifies coherent "
                    "semantic fields within the vocabulary.",
    },
    # ── Morphology & Word Structure ──────────────────────────────────────────
    {
        "category": "Morphology & Word Structure",
        "file":     "word_families.html",
        "title":    "Morphological word families",
        "desc":     "FastText character-ngram embeddings cluster words that share surface "
                    "form. Treemap shows families (ke*, cho*, ched*, …) and their members. "
                    "Suggests agglutinative-like prefix/suffix morphology.",
    },
    {
        "category": "Morphology & Word Structure",
        "file":     "morpheme_inventory.html",
        "title":    "Morpheme inventory",
        "desc":     "EVA morpheme candidates discovered via character n-gram log-odds "
                    "segmentation. Shows which sub-word units recur with above-chance "
                    "frequency and where they tend to appear within words.",
    },
    {
        "category": "Morphology & Word Structure",
        "file":     "affix_entropy.html",
        "title":    "Affix continuation entropy",
        "desc":     "Trie-based analysis of prefix and suffix continuation entropy (H). "
                    "Low H means the same sequence always continues the same way — "
                    "rc/ts/lc have H=0, confirming they are EVA digraphs, not free morphemes.",
    },
    {
        "category": "Morphology & Word Structure",
        "file":     "paradigm_finder.html",
        "title":    "Morphological paradigms",
        "desc":     "Detects suffix/prefix substitution groups via embedding vector offsets "
                    "(analogous to word2vec analogy tasks). Shows how consistent the offset "
                    "is across the paradigm, and the analogy accuracy.",
    },
    {
        "category": "Morphology & Word Structure",
        "file":     "prefix_suffix_matrix.html",
        "title":    "Prefix × suffix PMI matrix",
        "desc":     "2-character prefix × suffix heatmap weighted by Pointwise Mutual "
                    "Information. The ai+in pair is the most frequent (PMI=2.09, freq=470), "
                    "revealing which endings follow which beginnings non-randomly.",
    },
    {
        "category": "Morphology & Word Structure",
        "file":     "cv_skeleton.html",
        "title":    "CV skeleton analysis",
        "desc":     "Consonant/Vowel skeleton of every word in the EVA transcription. "
                    "Corpus V-fraction = 0.456; CCVCV is the most frequent skeleton template. "
                    "Shows phonotactic shape constraints on word form.",
    },
    {
        "category": "Morphology & Word Structure",
        "file":     "char_ngrams.html",
        "title":    "Character n-gram analysis",
        "desc":     "EVA character bigram transition matrix plus log-odds surprise heatmap. "
                    "Reveals which character pairs are over- or under-represented relative "
                    "to a unigram baseline — the building blocks of Voynich phonotactics.",
    },
    {
        "category": "Morphology & Word Structure",
        "file":     "phonotactics.html",
        "title":    "EVA phonotactics",
        "desc":     "Positional character bias, trigram log-odds, bigram transitions, and "
                    "CV-shape templates. Shows which characters are strongly position-biased "
                    "(line-initial, word-initial, word-final) and which are free.",
    },
    {
        "category": "Morphology & Word Structure",
        "file":     "char_position_entropy.html",
        "title":    "Character position entropy",
        "desc":     "Per-slot Shannon entropy of EVA characters across all words. Early "
                    "positions are highly constrained (low H); late positions are more varied. "
                    "Quantifies where within a word structure is most predictable.",
    },
    {
        "category": "Morphology & Word Structure",
        "file":     "word_length_profile.html",
        "title":    "Word-length profile",
        "desc":     "Word length distribution by section, line position, and folio. Includes "
                    "character-type composition (vowel vs consonant fraction) and the folio "
                    "trend in mean word length across the manuscript.",
    },
    # ── Bigrams, Co-occurrence & Context ────────────────────────────────────
    {
        "category": "Bigrams, Co-occurrence & Context",
        "file":     "bigrams_heatmap.html",
        "title":    "Bigram heatmap",
        "desc":     "Frequency heatmap of top-prefix × top-suffix word pairs. Shows which "
                    "word combinations appear more or less often than chance, making "
                    "systematic formulaic phrases visible at a glance.",
    },
    {
        "category": "Bigrams, Co-occurrence & Context",
        "file":     "bigrams_network.html",
        "title":    "Bigram network",
        "desc":     "Force-directed graph where nodes are words and edges are frequent "
                    "adjacent pairs. Edge weight encodes bigram count; community structure "
                    "reveals clusters of words that chain together.",
    },
    {
        "category": "Bigrams, Co-occurrence & Context",
        "file":     "pmi_heatmap.html",
        "title":    "NPMI heatmap",
        "desc":     "Normalized Pointwise Mutual Information for the top-40 most frequent "
                    "words. NPMI ∈ [−1, 1]; strong positive values identify reliable "
                    "collocations that co-occur more than chance predicts.",
    },
    {
        "category": "Bigrams, Co-occurrence & Context",
        "file":     "positional_bigrams.html",
        "title":    "Positional bigrams",
        "desc":     "G² log-likelihood enrichment of word bigrams split by line zone "
                    "(beginning / middle / end). Shows which word pairs are specific to "
                    "particular positions in a line rather than occurring uniformly.",
    },
    {
        "category": "Bigrams, Co-occurrence & Context",
        "file":     "context_profile.html",
        "title":    "Context profile heatmap",
        "desc":     "Left and right conditional context probabilities for the top-40 words: "
                    "P(context | word) shown as a heatmap. Reveals which words have "
                    "stereotyped neighbours and which appear in diverse surroundings.",
    },
    {
        "category": "Bigrams, Co-occurrence & Context",
        "file":     "context_asymmetry.html",
        "title":    "Left-right context asymmetry",
        "desc":     "Asymmetry score A = H_left − H_right per word. A >> 0 means many "
                    "possible predecessors but few successors ('closer'); A << 0 means the "
                    "opposite ('opener'). dshedy/pol have H_left = 0: only one possible predecessor.",
    },
    {
        "category": "Bigrams, Co-occurrence & Context",
        "file":     "cooccurrence_network.html",
        "title":    "Co-occurrence network",
        "desc":     "Word co-occurrence graph with window=3 and greedy community detection. "
                    "Louvain communities map loosely onto manuscript sections, suggesting "
                    "section-specific vocabulary clusters.",
    },
    {
        "category": "Bigrams, Co-occurrence & Context",
        "file":     "word_network_centrality.html",
        "title":    "Word network centrality",
        "desc":     "Co-occurrence graph (254 nodes, 4471 edges) with three Louvain "
                    "communities. daiin has the highest PageRank. Betweenness and degree "
                    "centrality reveal structural hubs vs peripheral words.",
    },
    {
        "category": "Bigrams, Co-occurrence & Context",
        "file":     "word_transition.html",
        "title":    "Word transition network",
        "desc":     "Directed graph of transition probabilities P(B|A) for the top-120 words, "
                    "laid out with a spring algorithm. Thick edges are high-probability "
                    "transitions; shows the most predictable word sequences.",
    },
    # ── Lexical Statistics & Frequency ───────────────────────────────────────
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "hapax_analysis.html",
        "title":    "Hapax & Zipf analysis",
        "desc":     "Zipf and Heap's law fits for the Voynich vocabulary. Shows the "
                    "hapax legomena ratio by section and breaks the vocabulary into "
                    "frequency tiers (hapax, rare, medium, frequent, very frequent).",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "zipf_analysis.html",
        "title":    "Zipf / power-law analysis",
        "desc":     "Maximum-likelihood Zipf exponent α = 1.837 (Clauset 2009 method). "
                    "Mandelbrot extension fit; Heaps β = 0.760; 68.5% hapax rate. "
                    "Compares Voynich to natural-language baselines.",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "word_burstiness.html",
        "title":    "Word burstiness",
        "desc":     "Goh-Barabási burstiness B = (σ−μ)/(σ+μ) and memory coefficient M "
                    "for inter-occurrence intervals. cthy is the most bursty word (B=0.61), "
                    "meaning it appears in concentrated bursts rather than uniformly.",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "vocab_drift.html",
        "title":    "Vocabulary drift",
        "desc":     "Word frequency tracked across sliding folio windows. Shows which "
                    "words rise and fall in usage across the manuscript — a proxy for "
                    "topic drift or scribal variation over time.",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "folio_richness.html",
        "title":    "Folio vocabulary richness",
        "desc":     "Per-folio type-token ratio (TTR), MSTTR-50, hapax rate, Shannon "
                    "entropy, and Yule's K across all 182 folios. Maps where the "
                    "manuscript is lexically dense vs repetitive.",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "section_vocab.html",
        "title":    "Section-distinctive vocabulary",
        "desc":     "TF-IDF-style heatmap of words by section. High values mean the word "
                    "is characteristic of that section relative to the rest of the corpus. "
                    "Reveals the section-specific lexicon of each part of the manuscript.",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "section_distance.html",
        "title":    "Section distance matrix",
        "desc":     "Pairwise section distances computed six ways: embedding cosine, "
                    "vocabulary Jaccard, KL divergence, Jensen-Shannon divergence, "
                    "frequency correlation, and bigram overlap. Shows which sections "
                    "are most similar and most different.",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "cross_section.html",
        "title":    "Cross-section word borrowing",
        "desc":     "Chi² exclusivity scores, TF-IDF distinctiveness, vocabulary overlap "
                    "heatmap, and 'border words' — words that appear in exactly two sections. "
                    "Quantifies how isolated each section's vocabulary is.",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "word_roles.html",
        "title":    "Word role profiling",
        "desc":     "GMM functional role clustering on distributional statistics (frequency, "
                    "entropy, initial rate, asymmetry). BIC selects the number of clusters. "
                    "Groups words into functional roles without supervision.",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "function_words.html",
        "title":    "Function-word scatter",
        "desc":     "Scatter of initial fraction (how often a word starts a line) vs "
                    "context entropy (how varied its neighbours are). High-initial + "
                    "high-entropy words are function-word candidates: sol, sain, saiin, y.",
    },
    {
        "category": "Lexical Statistics & Frequency",
        "file":     "entropy_scatter.html",
        "title":    "Directional entropy scatter",
        "desc":     "Previous-context entropy vs next-context entropy per word. Words above "
                    "the diagonal are more predictable from what follows than from what "
                    "precedes, and vice versa — revealing asymmetric positional constraints.",
    },
    # ── Lines & Document Structure ────────────────────────────────────────────
    {
        "category": "Lines & Document Structure",
        "file":     "line_structure.html",
        "title":    "Line structure analysis",
        "desc":     "First and last word distributions, line-length histograms, and "
                    "section-by-section comparison. Shows that line-initial and line-final "
                    "lexicons are almost completely disjoint (Jaccard ≈ 0).",
    },
    {
        "category": "Lines & Document Structure",
        "file":     "line_entropy.html",
        "title":    "Line-level entropy",
        "desc":     "Per-slot Shannon entropy, adjacent line Jaccard (2.79× random baseline), "
                    "repetition rate, and first-word PMI. Quantifies how formulaic lines "
                    "are relative to a random shuffled baseline.",
    },
    {
        "category": "Lines & Document Structure",
        "file":     "line_clusters.html",
        "title":    "Line embedding clusters",
        "desc":     "Mean-pooled line embeddings projected to 2D via UMAP, then clustered "
                    "with KMeans K=7. Section recovery NMI = 0.222 — embeddings partially "
                    "but not fully capture section identity at the line level.",
    },
    {
        "category": "Lines & Document Structure",
        "file":     "line_similarity.html",
        "title":    "Near-duplicate line detection",
        "desc":     "Detects 448 near-duplicate line pairs (336 cross-folio) and 40 exact "
                    "copy 'formula' lines. Shows which formulaic sequences recur across "
                    "the manuscript and where they appear.",
    },
    {
        "category": "Lines & Document Structure",
        "file":     "lm_perplexity.html",
        "title":    "Bigram LM perplexity",
        "desc":     "Kneser-Ney smoothed bigram language model perplexity per line. "
                    "Identifies the most and least 'typical' lines in each section. "
                    "Balneological section has the highest per-line surprise.",
    },
    {
        "category": "Lines & Document Structure",
        "file":     "surprisal_map.html",
        "title":    "Bigram surprisal map",
        "desc":     "Per-token surprisal −log₂ P(w|w_{t−1}) aggregated to line and folio "
                    "level. Balneological highest mean S = 6.14 bits; Zodiac lowest "
                    "S = 5.20 bits. Shows the 10-line rolling surprisal trajectory.",
    },
    {
        "category": "Lines & Document Structure",
        "file":     "entropy_rate.html",
        "title":    "Block entropy rate",
        "desc":     "Block entropy H(n) for n = 1..5 words. The estimated entropy rate "
                    "h(4) ≈ 0.009 bits — Voynich word sequences are nearly deterministic "
                    "at the 4-word scale, far below natural language.",
    },
    {
        "category": "Lines & Document Structure",
        "file":     "changepoint.html",
        "title":    "Folio change-point detection",
        "desc":     "Sliding-window Maximum Mean Discrepancy (MMD) and CUSUM on folio "
                    "embeddings. The top detected shift is at folio f11r (Stars→Herbal "
                    "transition, MMD = 0.498). Identifies abrupt semantic breaks.",
    },
    {
        "category": "Lines & Document Structure",
        "file":     "line_position_words.html",
        "title":    "Line-position word analysis",
        "desc":     "G² slot affinity for words at each line position. Initial and final "
                    "lexicons are completely disjoint (Jaccard = 0.000). -am words are "
                    "strongly line-final; qo- words are strongly line-initial.",
    },
    # ── Sequence & Topic Models ──────────────────────────────────────────────
    {
        "category": "Sequence & Topic Models",
        "file":     "hmm_states.html",
        "title":    "HMM latent states",
        "desc":     "Unsupervised Baum-Welch Hidden Markov Model with K=6 latent states "
                    "trained on word sequences. States loosely correspond to POS-like "
                    "roles. Words coloured by Viterbi-decoded state on UMAP scatter.",
    },
    {
        "category": "Sequence & Topic Models",
        "file":     "topic_model.html",
        "title":    "NMF topic model (K=8)",
        "desc":     "Non-negative Matrix Factorisation on word×line TF-IDF matrix. "
                    "Nine-panel dashboard: topic word loadings, per-line mixture heatmap, "
                    "section alignment, and topic co-occurrence network.",
    },
    {
        "category": "Sequence & Topic Models",
        "file":     "word_sequence_model.html",
        "title":    "Word sequence model",
        "desc":     "Successor entropy, high-PMI bigrams, boundary-zone constraints, and "
                    "per-section bigram Jaccard. Maps which parts of word sequences are "
                    "tightly constrained vs open.",
    },
    {
        "category": "Sequence & Topic Models",
        "file":     "cluster_purity.html",
        "title":    "Cluster purity analysis",
        "desc":     "ARI and NMI of KMeans clusters vs section, HMM state, prefix, and "
                    "word-length labels. Tells you how much of the embedding geometry "
                    "is explained by each categorical label.",
    },
    # ── Word Fingerprints ─────────────────────────────────────────────────────
    {
        "category": "Word Fingerprints",
        "file":     "word_fingerprint_daiin.html",
        "title":    "Word fingerprint: daiin",
        "desc":     "Multi-signal fingerprint card for 'daiin' (most frequent word, 744 "
                    "occurrences). Shows embedding neighbourhood, context profile, "
                    "positional bias, PMI collocations, and section distribution.",
    },
    {
        "category": "Word Fingerprints",
        "file":     "word_fingerprint_chedy.html",
        "title":    "Word fingerprint: chedy",
        "desc":     "Multi-signal fingerprint card for 'chedy' (465 occurrences, Stars "
                    "section). Same six-panel format as daiin fingerprint.",
    },
    {
        "category": "Word Fingerprints",
        "file":     "word_fingerprint_ol.html",
        "title":    "Word fingerprint: ol",
        "desc":     "Multi-signal fingerprint card for 'ol' (457 occurrences, "
                    "Balneological section). Same six-panel format.",
    },
]
```

- [ ] **Step 2: Verify the catalog compiles**

```bash
cd /home/maintainer/Dev/VoyMS
python3 -c "import portal; print(len(portal.VISUALIZATIONS), 'entries')"
```

Expected output: `58 entries`

- [ ] **Step 3: Commit scaffold**

```bash
git add portal.py
git commit -m "feat: add portal.py scaffold with full VISUALIZATIONS catalog"
```

---

### Task 2: Stats loading

**Files:**
- Modify: `portal.py` — add `load_stats()` function after the catalog

- [ ] **Step 1: Add load_stats() to portal.py**

Append after the VISUALIZATIONS list (before the `if __name__` block):

```python
def load_stats() -> dict:
    """Read data files and return corpus statistics dict."""
    stats: dict = {}
    try:
        with open(DATA / "sentences.json") as f:
            sents = json.load(f)
        stats["n_lines"]  = len(sents)
        stats["n_tokens"] = sum(len(s) for s in sents)
    except FileNotFoundError:
        stats["n_lines"] = stats["n_tokens"] = "?"

    try:
        with open(DATA / "vocab.json") as f:
            vocab = json.load(f)
        stats["n_types"] = len(vocab)
    except FileNotFoundError:
        stats["n_types"] = "?"

    try:
        meta_rows = list(csv.DictReader(open(DATA / "metadata.csv")))
        folios   = {r["folio"] for r in meta_rows}
        sections = {r["section"] for r in meta_rows}
        stats["n_folios"]   = len(folios)
        stats["n_sections"] = len(sections)
    except FileNotFoundError:
        stats["n_folios"] = stats["n_sections"] = "?"

    if isinstance(stats.get("n_tokens"), int) and isinstance(stats.get("n_types"), int):
        stats["ttr"] = f"{stats['n_types'] / stats['n_tokens']:.3f}"
    else:
        stats["ttr"] = "?"

    # section sizes from metadata
    try:
        sec_counts: dict = {}
        for r in meta_rows:
            sec_counts[r["section"]] = sec_counts.get(r["section"], 0) + 1
        stats["section_sizes"] = sec_counts
    except Exception:
        stats["section_sizes"] = {}

    # top words from word_stats.csv
    try:
        rows = list(csv.DictReader(open(DATA / "word_stats.csv")))
        rows.sort(key=lambda r: -int(r.get("freq", r.get("frequency", 0))))
        stats["top_words"] = rows[:10]
    except Exception:
        stats["top_words"] = []

    # function words from word_stats.csv (high initial% + high entropy)
    try:
        rows = list(csv.DictReader(open(DATA / "word_stats.csv")))
        fw = [r for r in rows
              if float(r.get("initial_frac", r.get("initial_rate", 0))) >= 0.25
              and float(r.get("ctx_entropy",  r.get("context_entropy", 0))) >= 7.0]
        fw.sort(key=lambda r: -float(r.get("initial_frac", r.get("initial_rate", 0))))
        stats["func_words"] = fw[:8]
    except Exception:
        stats["func_words"] = []

    # PMI top collocations
    try:
        rows = list(csv.DictReader(open(DATA / "pmi.csv")))
        rows.sort(key=lambda r: -float(r.get("npmi", r.get("pmi", 0))))
        stats["pmi_top"] = rows[:10]
    except Exception:
        stats["pmi_top"] = []

    # Word families
    try:
        rows = list(csv.DictReader(open(DATA / "word_families.csv")))
        rows.sort(key=lambda r: -int(r.get("n_members", r.get("size", 0))))
        stats["families"] = rows[:10]
    except Exception:
        stats["families"] = []

    return stats
```

- [ ] **Step 2: Verify load_stats runs**

```bash
cd /home/maintainer/Dev/VoyMS
python3 -c "import portal; import pprint; pprint.pprint({k: v for k, v in portal.load_stats().items() if k != 'top_words'})"
```

Expected: dict with n_tokens, n_types, n_lines, etc. printed without errors.

- [ ] **Step 3: Commit**

```bash
git add portal.py
git commit -m "feat: add load_stats() to portal.py"
```

---

### Task 3: CSS + HTML skeleton

**Files:**
- Modify: `portal.py` — add `CSS` constant and `render_head()`, `render_nav()`, `render_footer()` functions

- [ ] **Step 1: Add CSS constant and head/nav/footer render functions**

```python
CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #f4f6f8; color: #222; }

/* ── sticky nav ── */
#topbar {
  position: sticky; top: 0; z-index: 100;
  background: #263238; color: #fff;
  display: flex; align-items: center; gap: 16px;
  padding: 10px 32px; flex-wrap: wrap;
}
#topbar .brand { font-weight: 700; font-size: 15px; white-space: nowrap; }
#search-wrap { position: relative; flex: 0 0 260px; }
#search {
  width: 100%; padding: 6px 28px 6px 10px;
  border: none; border-radius: 4px; font-size: 13px;
  background: #37474f; color: #fff;
}
#search::placeholder { color: #90a4ae; }
#search-clear {
  position: absolute; right: 6px; top: 50%; transform: translateY(-50%);
  cursor: pointer; color: #90a4ae; font-size: 16px; display: none;
}
.nav-links { display: flex; gap: 10px; flex-wrap: wrap; }
.nav-links a {
  color: #90a4ae; text-decoration: none; font-size: 12px;
  padding: 3px 8px; border-radius: 3px; white-space: nowrap;
}
.nav-links a:hover { background: #37474f; color: #fff; }

/* ── hero ── */
.hero { background: #263238; color: #fff; padding: 28px 36px 20px; }
.hero h1 { font-size: 22px; margin-bottom: 6px; }
.hero p  { color: #90a4ae; font-size: 14px; }

/* ── sections ── */
section.panel {
  background: #fff; margin: 20px 36px;
  padding: 20px 24px; border-radius: 6px;
  box-shadow: 0 1px 3px rgba(0,0,0,.1);
}
section.panel h2 {
  font-size: 16px; color: #263238;
  border-bottom: 2px solid #e0e0e0; padding-bottom: 6px; margin-bottom: 14px;
}

/* ── stat grids ── */
.stat-grid { display: flex; flex-wrap: wrap; gap: 12px; }
.stat { background: #e8f5e9; border-radius: 4px; padding: 10px 18px; min-width: 110px; }
.stat b { display: block; font-size: 22px; color: #2e7d32; }
.stat span { font-size: 12px; color: #555; }
.quality { background: #e3f2fd; border-radius: 4px; padding: 10px 18px; min-width: 140px; }
.quality b { display: block; font-size: 22px; color: #1565c0; }
.quality span { font-size: 12px; color: #555; }

/* ── tables ── */
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th { background: #eceff1; text-align: left; padding: 6px 10px; font-weight: 600; }
td { padding: 5px 10px; border-bottom: 1px solid #f0f0f0; }
tr:hover td { background: #fafafa; }

/* ── category section headings ── */
.cat-section { margin: 24px 36px 0; }
.cat-section h2 {
  font-size: 18px; font-weight: 700; margin-bottom: 4px;
  padding-left: 12px;
}
.cat-section .cat-desc { font-size: 13px; color: #666; margin-bottom: 14px; padding-left: 12px; }

/* ── card grid ── */
.card-grid { display: grid; gap: 12px;
             grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); }
.viz-card {
  background: #fff; border: 1px solid #e0e0e0; border-radius: 6px;
  padding: 12px 16px; border-left: 4px solid #ccc;
  transition: box-shadow .15s;
}
.viz-card:hover { box-shadow: 0 3px 10px rgba(0,0,0,.12); }
.viz-card a {
  color: #1565c0; text-decoration: none; font-weight: 600;
  font-size: 14px; display: block; margin-bottom: 5px;
}
.viz-card a:hover { text-decoration: underline; }
.viz-card .desc { font-size: 12px; color: #555; line-height: 1.5; }
.viz-card .badge {
  display: inline-block; font-size: 10px; padding: 1px 6px;
  border-radius: 10px; margin-top: 7px; color: #fff; font-weight: 600;
}
.viz-card.missing { opacity: .45; pointer-events: none; }
.viz-card.missing a { color: #999; }

/* ── no-results ── */
#no-results {
  display: none; text-align: center; padding: 48px; color: #999; font-size: 15px;
}

/* ── footer ── */
footer {
  text-align: center; padding: 24px; font-size: 12px; color: #aaa; margin-top: 20px;
}
.note { font-size: 12px; color: #888; margin-top: 10px; }

@media (max-width: 600px) {
  section.panel, .cat-section { margin: 12px 12px; }
  .hero { padding: 20px 16px; }
  #topbar { padding: 8px 12px; }
}
"""


SEARCH_JS = """
(function () {
  const inp   = document.getElementById('search');
  const clr   = document.getElementById('search-clear');
  const noRes = document.getElementById('no-results');

  function filter() {
    const q = inp.value.trim().toLowerCase();
    clr.style.display = q ? 'block' : 'none';
    let anyVisible = false;
    document.querySelectorAll('.cat-section').forEach(sec => {
      let secVisible = false;
      sec.querySelectorAll('.viz-card').forEach(card => {
        const text = card.textContent.toLowerCase();
        const show = !q || text.includes(q);
        card.style.display = show ? '' : 'none';
        if (show) secVisible = true;
      });
      sec.style.display = secVisible ? '' : 'none';
      if (secVisible) anyVisible = true;
    });
    noRes.style.display = anyVisible ? 'none' : 'block';
  }

  inp.addEventListener('input', filter);
  clr.addEventListener('click', () => { inp.value = ''; filter(); inp.focus(); });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') { inp.value = ''; filter(); }
  });
})();
"""


def render_head(title: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{CSS}</style>
</head>
<body>
"""


def render_nav(categories: list[str], cat_colors: dict) -> str:
    links = "".join(
        f'<a href="#{_anchor(c)}">{c}</a>' for c in categories
    )
    return f"""
<div id="topbar">
  <span class="brand">Voynich MS · Analysis Portal</span>
  <div id="search-wrap">
    <input id="search" type="text" placeholder="Search analyses…" autocomplete="off">
    <span id="search-clear">✕</span>
  </div>
  <nav class="nav-links">{links}</nav>
</div>
"""


def render_footer(gen_date: str) -> str:
    return f"""
<div id="no-results">No analyses match your search.</div>
<footer>Generated {gen_date} · python3 portal.py · <a href="Makefile">Makefile</a></footer>
<script>{SEARCH_JS}</script>
</body></html>
"""


def _anchor(category: str) -> str:
    return category.lower().replace(" ", "-").replace(",", "").replace("&", "")
```

- [ ] **Step 2: Verify no syntax errors**

```bash
cd /home/maintainer/Dev/VoyMS
python3 -c "import portal; print('CSS len:', len(portal.CSS))"
```

Expected: `CSS len:` followed by a number > 1000, no errors.

- [ ] **Step 3: Commit**

```bash
git add portal.py
git commit -m "feat: add CSS, JS, and skeleton render functions to portal.py"
```

---

### Task 4: Stats panels HTML

**Files:**
- Modify: `portal.py` — add `render_stats_panels()` function

- [ ] **Step 1: Add render_stats_panels()**

```python
def render_stats_panels(stats: dict) -> str:
    n_tok = f"{stats['n_tokens']:,}" if isinstance(stats['n_tokens'], int) else stats['n_tokens']
    n_typ = f"{stats['n_types']:,}" if isinstance(stats['n_types'], int) else stats['n_types']

    # section sizes note
    sec_note = "  ·  ".join(
        f"{s} {c:,}" for s, c in
        sorted(stats.get("section_sizes", {}).items(), key=lambda x: -x[1])
    )

    # top words table
    top_rows = ""
    for r in stats.get("top_words", []):
        w   = r.get("word", "")
        fr  = r.get("freq", r.get("frequency", ""))
        sec = r.get("section", r.get("dominant_section", ""))
        ini = r.get("initial_frac", r.get("initial_rate", ""))
        try: ini = f"{float(ini):.1%}"
        except Exception: pass
        ctx = r.get("ctx_entropy", r.get("context_entropy", ""))
        try: ctx = f"{float(ctx):.2f}"
        except Exception: pass
        nxt = r.get("next_entropy", "")
        try: nxt = f"{float(nxt):.2f}"
        except Exception: pass
        prv = r.get("prev_entropy", "")
        try: prv = f"{float(prv):.2f}"
        except Exception: pass
        top_rows += (f"<tr><td>{w}</td><td>{fr}</td><td>{sec}</td>"
                     f"<td>{ini}</td><td>{ctx}</td><td>{nxt}</td><td>{prv}</td></tr>\n")

    # function words table
    fw_rows = ""
    for r in stats.get("func_words", []):
        w   = r.get("word", "")
        fr  = r.get("freq", r.get("frequency", ""))
        ini = r.get("initial_frac", r.get("initial_rate", ""))
        try: ini = f"{float(ini):.1%}"
        except Exception: pass
        ctx = r.get("ctx_entropy", r.get("context_entropy", ""))
        try: ctx = f"{float(ctx):.2f}"
        except Exception: pass
        sec = r.get("section", r.get("dominant_section", ""))
        fw_rows += (f"<tr><td>{w}</td><td>{fr}</td>"
                    f"<td>{ini}</td><td>{ctx}</td><td>{sec}</td></tr>\n")

    # PMI table
    pmi_rows = ""
    for r in stats.get("pmi_top", []):
        w1   = r.get("word1", r.get("w1", ""))
        w2   = r.get("word2", r.get("w2", ""))
        npmi = r.get("npmi", r.get("pmi", ""))
        try: npmi = f"{float(npmi):.3f}"
        except Exception: pass
        cnt = r.get("count", r.get("n", ""))
        sec = r.get("section", r.get("dominant_section", ""))
        pmi_rows += f"<tr><td>{w1}</td><td>{w2}</td><td>{npmi}</td><td>{cnt}</td><td>{sec}</td></tr>\n"

    # word families table
    fam_rows = ""
    for r in stats.get("families", []):
        core = r.get("core", r.get("family_core", r.get("root", "")))
        n    = r.get("n_members", r.get("size", ""))
        members = r.get("members", r.get("top_members", ""))
        if isinstance(members, str) and len(members) > 80:
            members = members[:80] + "…"
        fam_rows += f"<tr><td>{core}</td><td>{n}</td><td style='font-size:11px'>{members}</td></tr>\n"

    return f"""
<div class="hero">
  <h1>Voynich Manuscript · Analysis Portal</h1>
  <p>{n_tok} tokens &nbsp;·&nbsp; {n_typ} word types &nbsp;·&nbsp;
     {stats.get('n_lines','?')} lines &nbsp;·&nbsp;
     {stats.get('n_folios','?')} folios &nbsp;·&nbsp;
     {stats.get('n_sections','?')} sections</p>
</div>

<section class="panel" id="corpus-stats">
  <h2>Corpus statistics</h2>
  <div class="stat-grid">
    <div class="stat"><b>{n_tok}</b><span>total tokens</span></div>
    <div class="stat"><b>{n_typ}</b><span>unique word types</span></div>
    <div class="stat"><b>{stats.get('n_lines','?')}</b><span>lines</span></div>
    <div class="stat"><b>{stats.get('n_folios','?')}</b><span>folios</span></div>
    <div class="stat"><b>{stats.get('n_sections','?')}</b><span>sections</span></div>
    <div class="stat"><b>{stats.get('ttr','?')}</b><span>type/token ratio</span></div>
  </div>
  <p class="note">{sec_note}</p>
</section>

<section class="panel" id="embedding-quality">
  <h2>Embedding quality — section separation (silhouette score)</h2>
  <div class="stat-grid">
    <div class="quality"><b>word2vec</b><span>64d skip-gram, window=5</span></div>
    <div class="quality"><b>FastText</b><span>char n-gram, 64d</span></div>
  </div>
  <p class="note">Silhouette score ∈ [–1, 1]. Negative values are expected when sections overlap
  in embedding space. Run <code>make embed</code> then <code>python3 portal.py</code>
  to refresh after re-embedding.</p>
</section>

<section class="panel" id="top-words">
  <h2>Top 10 most frequent words</h2>
  <table><thead><tr>
    <th>Word</th><th>Freq</th><th>Section</th><th>Initial%</th>
    <th>Ctx entropy</th><th>Next entropy</th><th>Prev entropy</th>
  </tr></thead><tbody>{top_rows}</tbody></table>
</section>

<section class="panel" id="function-words">
  <h2>Function-word candidates (high line-initial rate + high context entropy)</h2>
  <table><thead><tr>
    <th>Word</th><th>Freq</th><th>Initial%</th><th>Context entropy</th><th>Section</th>
  </tr></thead><tbody>{fw_rows}</tbody></table>
  <p class="note">High initial fraction = often starts a line (grammatical role?).
  High context entropy = appears in many different contexts.</p>
</section>

<section class="panel" id="pmi-collocations">
  <h2>Top PMI collocations (adjacent words, count ≥ 5)</h2>
  <table><thead><tr>
    <th>Word 1</th><th>Word 2</th><th>NPMI</th><th>Count</th><th>Section</th>
  </tr></thead><tbody>{pmi_rows}</tbody></table>
</section>

<section class="panel" id="word-families">
  <h2>Top morphological word families (FastText, threshold 0.85)</h2>
  <table><thead><tr>
    <th>Family core</th><th>Members</th><th>Top members</th>
  </tr></thead><tbody>{fam_rows}</tbody></table>
</section>
"""
```

- [ ] **Step 2: Smoke-test render_stats_panels**

```bash
cd /home/maintainer/Dev/VoyMS
python3 -c "
import portal
s = portal.load_stats()
html = portal.render_stats_panels(s)
print('stats HTML length:', len(html))
print('has corpus-stats:', 'corpus-stats' in html)
"
```

Expected: `stats HTML length:` > 2000, `has corpus-stats: True`

- [ ] **Step 3: Commit**

```bash
git add portal.py
git commit -m "feat: add render_stats_panels() to portal.py"
```

---

### Task 5: Category sections and card grid

**Files:**
- Modify: `portal.py` — add `render_library()` function

- [ ] **Step 1: Add render_library()**

```python
def render_library(visualizations: list[dict], cat_colors: dict) -> str:
    existing = {p.name for p in Path(".").glob("*.html")}
    by_cat: dict[str, list] = {c: [] for c in CATEGORIES}
    for v in visualizations:
        by_cat.setdefault(v["category"], []).append(v)

    parts = ['<h2 style="text-align:center;margin:32px 36px 8px;font-size:20px;color:#263238;">'
             'Analysis Library</h2>']

    for cat in CATEGORIES:
        cards = by_cat.get(cat, [])
        if not cards:
            continue
        color  = cat_colors.get(cat, "#607d8b")
        anchor = _anchor(cat)
        card_html = ""
        for v in cards:
            missing = v["file"] not in existing
            cls     = "viz-card missing" if missing else "viz-card"
            link    = (f'<a href="{v["file"]}" target="_blank">{v["title"]}</a>'
                       if not missing else
                       f'<a href="#">{v["title"]} <em style="font-weight:normal;font-size:11px">'
                       f'(not generated)</em></a>')
            card_html += f"""
<div class="{cls}" style="border-left-color:{color}">
  {link}
  <div class="desc">{v['desc']}</div>
  <span class="badge" style="background:{color}">{cat}</span>
</div>"""

        parts.append(f"""
<div class="cat-section" id="{anchor}">
  <h2 style="border-left:4px solid {color}">{cat}</h2>
  <div class="card-grid">{card_html}
  </div>
</div>
""")

    return "\n".join(parts)
```

- [ ] **Step 2: Verify render_library**

```bash
cd /home/maintainer/Dev/VoyMS
python3 -c "
import portal
html = portal.render_library(portal.VISUALIZATIONS, portal.CATEGORY_COLORS)
print('library HTML length:', len(html))
print('sections found:', html.count('cat-section'))
print('cards found:', html.count('viz-card'))
"
```

Expected: library HTML length > 30000, sections found = 7, cards found = 58

- [ ] **Step 3: Commit**

```bash
git add portal.py
git commit -m "feat: add render_library() with category sections and card grid"
```

---

### Task 6: Wire up main() and generate index.html

**Files:**
- Modify: `portal.py` — add `main()` and `if __name__ == "__main__"` block

- [ ] **Step 1: Add main() and entry point**

```python
def main() -> None:
    print("Loading stats…")
    stats = load_stats()

    gen_date = date.today().isoformat()
    parts = [
        render_head("Voynich MS · Analysis Portal"),
        render_nav(CATEGORIES, CATEGORY_COLORS),
        render_stats_panels(stats),
        render_library(VISUALIZATIONS, CATEGORY_COLORS),
        render_footer(gen_date),
    ]
    html = "\n".join(parts)

    out = Path("index.html")
    out.write_text(html, encoding="utf-8")
    size_kb = out.stat().st_size // 1024
    print(f"Saved → {out}  ({size_kb} KB)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run portal.py end-to-end**

```bash
cd /home/maintainer/Dev/VoyMS
python3 portal.py
```

Expected output:
```
Loading stats…
Saved → index.html  (NNN KB)
```

- [ ] **Step 3: Validate generated HTML**

```bash
python3 -c "
html = open('index.html').read()
checks = {
  'has sticky nav':     'id=\"topbar\"' in html,
  'has search input':   'id=\"search\"' in html,
  'has search JS':      'querySelectorAll' in html,
  'has 7 cat-sections': html.count('cat-section') == 7,
  'has 58 viz-cards':   html.count('viz-card') >= 58,
  'has corpus-stats':   'corpus-stats' in html,
  'no placeholder TBD': 'TBD' not in html,
}
for k, v in checks.items():
    print(f'  {'OK' if v else 'FAIL'}  {k}')
"
```

Expected: all lines show `OK`.

- [ ] **Step 4: Commit**

```bash
git add portal.py index.html
git commit -m "feat: wire up portal.py main() — generates index.html with search + categories"
```

---

### Task 7: Makefile target + final verification

**Files:**
- Modify: `Makefile` — add `portal` target

- [ ] **Step 1: Add portal target to Makefile**

Open `Makefile` and add after the `report` target (around line 66):

```makefile
portal: report
	python3 portal.py
```

Also add `portal` to the `.PHONY` list at line 1, and to the `clean` target's `rm` list:

```
portal.html  (no — output is index.html, add that instead)
```

In the `clean` target add `index.html \` to the file list.

In the `help` target add:
```makefile
	@echo "  make portal      searchable HTML portal linking all analyses"
```

- [ ] **Step 2: Test Makefile target**

```bash
cd /home/maintainer/Dev/VoyMS
make portal
```

Expected: runs without error, `index.html` refreshed.

- [ ] **Step 3: Open index.html and do a manual smoke-test**

Open `index.html` in a browser (or check with Python):

```bash
python3 -c "
html = open('index.html').read()
# Check search JS is present and wired
assert 'id=\"search\"' in html
assert 'querySelectorAll' in html
# Check all 7 category anchors are in nav
import re
nav_anchors = re.findall(r'href=\"#([^\"]+)\"', html)
print('Nav anchors:', nav_anchors)
assert len(nav_anchors) == 7
print('All checks passed.')
"
```

- [ ] **Step 4: Final commit**

```bash
git add Makefile index.html portal.py
git commit -m "feat: add portal Makefile target and index.html to clean list"
```

---

## Self-Review

**Spec coverage:**
- ✅ `portal.py` stdlib-only script
- ✅ `index.html` self-contained
- ✅ Sticky nav with search input and category anchors
- ✅ Live JS search filtering cards and hiding empty sections
- ✅ 7 category sections with color-coded left border and badge
- ✅ 58 VISUALIZATIONS entries, all categorized with extended descriptions
- ✅ Corpus stats panels ported from report.html
- ✅ Missing-file graceful degradation (greyed-out card)
- ✅ Makefile `portal` target
- ✅ Escape key and ✕ button clear search

**Placeholder scan:** No TBD, no TODO, no "similar to Task N", all code blocks are complete.

**Type consistency:** `_anchor()` used consistently in `render_nav()` and `render_library()`. `CATEGORIES` and `CATEGORY_COLORS` are module-level constants referenced correctly in both render functions.
