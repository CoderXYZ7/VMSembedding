# Voynich Analysis Portal — Design Spec
**Date:** 2026-05-14

## Goal
Replace the current `report.html` (25-card stub) with a fully-featured static HTML portal
`index.html` that serves as a searchable library for all 58+ analyses in the project.
Audience: both personal quick-reference and public sharing with researchers unfamiliar with the codebase.

## Output
- `portal.py` — Python 3 stdlib-only script, run once to regenerate
- `index.html` — fully self-contained (no CDN, no server), opens in any browser

## Structure of index.html

### Header / hero
- Title, generation date, corpus stats strip (tokens, types, lines, folios)

### Sticky top bar
- Site title (left)
- Live search input (right) — filters all cards in all sections as you type; matches on card title + description; clears with ✕ button
- Section navigation links (anchor links to each category)

### Stats panels (from existing report.html, kept verbatim)
- Corpus statistics grid
- Embedding quality (silhouette scores)
- Top-10 words table
- Function-word candidates table
- Prefix-frame words table
- Top PMI collocations table
- Morphological word families table

### Visualization library (7 category sections)
Each section has an `<h2>` anchor + a responsive card grid. Each card shows:
- Bold title (link to HTML file, opens in new tab)
- 1–3 sentence description (slightly extended from current one-liners where needed for clarity)
- Category badge (subtle pill label)

**Categories and contents:**

1. **Embeddings & Semantic Space**
   voynich_embeddings, folio_embeddings, voynich_3d, embed_stability, ppmi_vectors,
   sif_embeddings, folio_drift, folio_similarity_matrix, nn_graph, similarity_matrix, semantic_fields

2. **Morphology & Word Structure**
   word_families, morpheme_inventory, affix_entropy, paradigm_finder, prefix_suffix_matrix,
   cv_skeleton, char_ngrams, phonotactics, char_position_entropy, word_length_profile

3. **Bigrams, Co-occurrence & Context**
   bigrams_heatmap, bigrams_network, pmi_heatmap, positional_bigrams, context_profile,
   context_asymmetry, cooccurrence_network, word_network_centrality, word_transition

4. **Lexical Statistics & Frequency**
   hapax_analysis, zipf_analysis, word_burstiness, vocab_drift, folio_richness,
   section_vocab, section_distance, cross_section, word_roles, function_words, entropy_scatter

5. **Lines & Document Structure**
   line_structure, line_entropy, line_clusters, line_similarity, lm_perplexity,
   surprisal_map, entropy_rate, changepoint, line_position_words

6. **Sequence & Topic Models**
   hmm_states, topic_model, word_sequence_model, cluster_purity

7. **Word Fingerprints**
   word_fingerprint_daiin, word_fingerprint_chedy, word_fingerprint_ol

### Footer
- Generation timestamp, link to Makefile targets

## Search behaviour
- Input is in the sticky nav bar, always visible
- JS filters `.viz-card` elements: hides cards where neither title nor description contains the query (case-insensitive)
- Hides entire category `<section>` if all its cards are hidden
- Shows a "no results" message if everything is hidden
- Clears on ✕ click or Escape key

## Styling
- Inherit existing color palette from report.html (`#263238` hero, `#1565c0` links, card grid)
- Responsive: 3 columns on wide, 2 on medium, 1 on mobile
- Cards highlight on hover with a left border accent in the section color
- Each category section has a distinct left-border color for quick visual scanning

## portal.py implementation
- Single file, no third-party imports
- Reads `data/metadata.csv`, `data/sentences.json`, `data/vocab.json`, `data/word_stats.csv`
  for live corpus stats (same as report.py)
- VISUALIZATIONS catalog defined inline as a list of dicts:
  `{file, title, description, category}`
- Generates index.html by string interpolation (no Jinja)
- Checks which HTML files actually exist; marks missing ones as greyed-out
- Added to Makefile as `portal` target (depends on `report`)
