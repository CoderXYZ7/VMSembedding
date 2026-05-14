# Voynich Manuscript Word Embeddings — Design Spec

**Date:** 2026-05-13  
**Status:** Approved

## Goal

Train word2vec embeddings on the Voynich Manuscript (IVTFF/EVA transcription) and produce an interactive 2D visualization to explore latent structure in the manuscript's vocabulary. Pure exploration — no decipherment goal.

## Input

`VT0e-n.txt` — full Voynich Manuscript transcription in IVTFF EvaT 2.0 format (~327KB). Words are dot-separated EVA tokens within tagged line records.

## Architecture

Four independent stages connected by files in `data/`:

```
VT0e-n.txt
    │
    ▼
parse.py        →  data/sentences.json   (list of token lists, one per line)
                   data/metadata.csv     (per-occurrence: word, folio, section, position)
    │
    ▼
embed.py        →  data/vocab.json       (word → index, sorted by frequency)
                   data/embeddings.npy   (vocab_size × 64, float32)
                   data/word_stats.csv   (word, index, freq, primary_section, mean_folio_pos)
    │
    ▼
reduce.py       →  data/embeddings_2d.npy  (vocab_size × 2, UMAP output)
    │
    ▼
visualize.py    →  interactive Plotly scatter in browser
```

Each stage is independently re-runnable. The visualizer reads only the final data files.

## Stage 1: Parser (`parse.py`)

### IVTFF line types

- **Header lines** (`<f1r>      <! $Q=A $P=A $F=a $B=1 $I=T $L=A ...>`) — carry section metadata. Extract: folio ID, `$I` (illustration type), `$Q` (quire), `$L` (language A/B).
- **Text lines** (`<f1r.3,+P0>       syaiir.sheky.or.ykaiin...`) — carry tokens. Split on `.`, strip special markers.

### Special markers to strip

| Marker | Meaning | Action |
|--------|---------|--------|
| `-` at line end | line joiner | skip token |
| `=` at line end | soft joiner | skip token |
| `{...}` | uncertain reading | keep inner text |
| `*` | unreadable | discard token |
| `%` | unreadable sequence | discard token |
| `!` inside token | alternative reading | keep first alternative |

### Section mapping (`$I` flag)

| `$I` value | Label |
|-----------|-------|
| H | Herbal |
| A | Astronomical |
| B | Balneological |
| Z | Zodiac |
| C | Cosmological |
| S | Stars |
| T | Text-only |
| (other) | Unknown |

### Outputs

- `sentences.json` — `[["syaiir","sheky","or",...], ...]`, one list per text line
- `metadata.csv` — columns: `word, folio, quire, section, language, line_idx, token_idx`

## Stage 2: Embedder (`embed.py`)

word2vec skip-gram via gensim:

| Param | Value | Rationale |
|-------|-------|-----------|
| `vector_size` | 64 | ~8k vocab; 64 dims is expressive yet fast |
| `window` | 5 | local glyph co-occurrence within a line |
| `min_count` | 3 | drops hapax legomena |
| `sg` | 1 | skip-gram (better on small corpus than CBOW) |
| `epochs` | 50 | more passes compensate for small corpus size |
| `seed` | 42 | reproducibility |

### Outputs

- `vocab.json` — `{"daiin": 0, "chol": 1, ...}` sorted by frequency descending
- `embeddings.npy` — float32 `(vocab_size, 64)`
- `word_stats.csv` — `word, index, frequency, primary_section, sections_seen, mean_folio_position`

`primary_section` is the section where the word appears most often. `mean_folio_position` is the average folio index (0.0 = first folio, 1.0 = last), giving a proxy for temporal/positional drift.

## Stage 3: Reducer (`reduce.py`)

UMAP dimensionality reduction via `umap-learn`:

| Param | Value |
|-------|-------|
| `n_components` | 2 |
| `n_neighbors` | 15 |
| `min_dist` | 0.1 |
| `random_state` | 42 |

### Output

- `embeddings_2d.npy` — float32 `(vocab_size, 2)`, same row order as `vocab.json`

## Stage 4: Visualizer (`visualize.py`)

Interactive Plotly scatter. Each point = one word in the vocabulary.

### Coloring modes (dropdown toggle)

1. **By section** — discrete color per section label
2. **By frequency** — continuous log-scaled colorscale
3. **By folio position** — continuous colorscale, early → late manuscript

### Hover tooltip

Shows: word, frequency, primary section, folio position value.

### Rendering

`plotly.offline.plot()` — opens in default browser, no server required.

## Dependencies

```
gensim>=4.3
umap-learn>=0.5
numpy
pandas
plotly
```

## File layout

```
VoyMS/
  VT0e-n.txt
  parse.py
  embed.py
  reduce.py
  visualize.py
  requirements.txt
  data/
    sentences.json
    metadata.csv
    vocab.json
    embeddings.npy
    word_stats.csv
    embeddings_2d.npy
  docs/superpowers/specs/
    2026-05-13-voynich-embeddings-design.md
```
