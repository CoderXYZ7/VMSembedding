# Project Structure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganise 64 Python scripts from the project root into `src/core/`, `src/analysis/`, `src/viz/`, and `src/cli/`, update the Makefile, and add `requirements.txt` and `README.md`.

**Architecture:** All scripts are moved with `git mv` (preserving history). The Makefile is updated by a one-shot Python patch script so no script source is touched — scripts already use `DATA = Path("data")` and are invoked from the project root, so all relative paths continue to resolve correctly.

**Tech Stack:** Python 3 stdlib (pathlib, re) for the Makefile patch; git for moves; no external tools.

---

### Task 1: Create src/ tree and move core scripts

**Files:**
- Create dirs: `src/core/`  `src/analysis/`  `src/viz/`  `src/cli/`
- Move (git mv): `parse.py` `embed.py` `embed_fasttext.py` `reduce.py` `folio_embed.py` → `src/core/`

- [ ] **Step 1: Create directories**

```bash
mkdir -p src/core src/analysis src/viz src/cli
```

- [ ] **Step 2: Move core scripts**

```bash
cd /home/maintainer/Dev/VoyMS
git mv parse.py          src/core/parse.py
git mv embed.py          src/core/embed.py
git mv embed_fasttext.py src/core/embed_fasttext.py
git mv reduce.py         src/core/reduce.py
git mv folio_embed.py    src/core/folio_embed.py
```

- [ ] **Step 3: Verify moves**

```bash
python3 -c "
import ast, pathlib
for f in ['src/core/parse.py','src/core/embed.py','src/core/embed_fasttext.py',
          'src/core/reduce.py','src/core/folio_embed.py']:
    ast.parse(pathlib.Path(f).read_text())
    print('OK', f)
"
```

Expected: five `OK src/core/…` lines, no errors.

- [ ] **Step 4: Commit**

```bash
git add src/
git commit -m "refactor: move core pipeline scripts to src/core/"
```

---

### Task 2: Move analysis scripts (52 files)

**Files:**
- Move (git mv): all 52 analysis scripts → `src/analysis/`

- [ ] **Step 1: Move all analysis scripts**

```bash
cd /home/maintainer/Dev/VoyMS
for script in \
  affix_entropy.py analyze.py bigrams.py changepoint.py \
  char_ngrams.py char_position_entropy.py cluster_purity.py \
  context_asymmetry.py context_profile.py cooccurrence_network.py \
  cross_section.py cv_skeleton.py embed_stability.py entropy_rate.py \
  entropy_scatter.py folio_centroid_drift.py folio_richness.py \
  folio_similarity_matrix.py function_words.py hapax_analysis.py \
  hidden_markov.py line_clusters.py line_entropy.py \
  line_position_words.py line_similarity.py line_structure.py \
  lm_perplexity.py morpheme_inventory.py nn_graph.py \
  paradigm_finder.py phonotactics.py pmi.py positional_bigrams.py \
  ppmi_vectors.py prefix_suffix_matrix.py section_distance.py \
  section_vocab.py semantic_fields.py sif_embeddings.py \
  similarity_matrix.py surprisal_map.py topic_model.py vocab_drift.py \
  word_burstiness.py word_families.py word_fingerprint.py \
  word_length_profile.py word_network_centrality.py word_roles.py \
  word_sequence_model.py word_transition.py zipf_analysis.py; do
  git mv "$script" "src/analysis/$script"
done
```

- [ ] **Step 2: Verify count**

```bash
ls src/analysis/ | wc -l
```

Expected: `52`

- [ ] **Step 3: Spot-check syntax on a sample**

```bash
python3 -c "
import ast, pathlib
for f in ['src/analysis/bigrams.py','src/analysis/topic_model.py',
          'src/analysis/word_fingerprint.py','src/analysis/surprisal_map.py']:
    ast.parse(pathlib.Path(f).read_text())
    print('OK', f)
"
```

Expected: four `OK src/analysis/…` lines.

- [ ] **Step 4: Commit**

```bash
git commit -m "refactor: move 52 analysis scripts to src/analysis/"
```

---

### Task 3: Move viz and cli scripts

**Files:**
- Move (git mv): `visualize.py` `visualize_dash.py` `visualize_3d.py` `report.py` `portal.py` → `src/viz/`
- Move (git mv): `neighbors.py` `analogy_discover.py` → `src/cli/`

- [ ] **Step 1: Move viz scripts**

```bash
cd /home/maintainer/Dev/VoyMS
git mv visualize.py      src/viz/visualize.py
git mv visualize_dash.py src/viz/visualize_dash.py
git mv visualize_3d.py   src/viz/visualize_3d.py
git mv report.py         src/viz/report.py
git mv portal.py         src/viz/portal.py
```

- [ ] **Step 2: Move cli scripts**

```bash
git mv neighbors.py       src/cli/neighbors.py
git mv analogy_discover.py src/cli/analogy_discover.py
```

- [ ] **Step 3: Verify root is clean**

```bash
ls /home/maintainer/Dev/VoyMS/*.py 2>/dev/null && echo "FAIL: .py files still in root" || echo "OK: root has no .py files"
```

Expected: `OK: root has no .py files`

- [ ] **Step 4: Verify new locations**

```bash
python3 -c "
import ast, pathlib
for f in ['src/viz/visualize.py','src/viz/portal.py',
          'src/cli/neighbors.py','src/cli/analogy_discover.py']:
    ast.parse(pathlib.Path(f).read_text())
    print('OK', f)
"
```

Expected: four `OK` lines.

- [ ] **Step 5: Commit**

```bash
git commit -m "refactor: move viz scripts to src/viz/, cli tools to src/cli/"
```

---

### Task 4: Update Makefile

**Files:**
- Modify: `Makefile` — update all `python3 script.py` calls to `python3 src/<subdir>/script.py`

- [ ] **Step 1: Write and run the patch script**

```bash
cd /home/maintainer/Dev/VoyMS
python3 - <<'PATCH'
import re, pathlib

CORE = {'parse.py','embed.py','embed_fasttext.py','reduce.py','folio_embed.py'}
VIZ  = {'visualize.py','visualize_dash.py','visualize_3d.py','report.py','portal.py'}
CLI  = {'neighbors.py','analogy_discover.py'}

def subdir(script):
    if script in CORE: return 'core'
    if script in VIZ:  return 'viz'
    if script in CLI:  return 'cli'
    return 'analysis'

mk = pathlib.Path('Makefile').read_text()

def replace(m):
    script = m.group(1)
    return f'python3 src/{subdir(script)}/{script}'

mk = re.sub(r'python3 ([\w]+\.py)', replace, mk)
pathlib.Path('Makefile').write_text(mk)
print('Makefile patched.')
PATCH
```

Expected: `Makefile patched.`

- [ ] **Step 2: Verify a sample of targets**

```bash
grep "python3 src/" Makefile | head -10
```

Expected: lines like `python3 src/core/parse.py`, `python3 src/analysis/bigrams.py`, etc.

- [ ] **Step 3: Verify no bare python3 calls remain in recipe lines**

```bash
grep -P '^\tpython3 \w+\.py' Makefile && echo "FAIL: bare calls remain" || echo "OK: all calls updated"
```

Expected: `OK: all calls updated`

- [ ] **Step 4: Dry-run key targets**

```bash
make -n parse 2>&1 | head -3
make -n portal 2>&1 | head -3
make -n all 2>&1 | head -6
```

Expected: output references `src/core/parse.py`, `src/viz/portal.py`, no errors about missing files.

- [ ] **Step 5: Commit**

```bash
git add Makefile
git commit -m "refactor: update Makefile to reference scripts under src/"
```

---

### Task 5: Create requirements.txt

**Files:**
- Create: `requirements.txt`

- [ ] **Step 1: Create requirements.txt**

```bash
cat > /home/maintainer/Dev/VoyMS/requirements.txt << 'EOF'
gensim==4.4.0
umap-learn==0.5.12
scikit-learn==1.8.0
numpy==2.4.3
pandas==3.0.3
plotly==6.7.0
scipy==1.17.1
networkx==3.6.1
hmmlearn==0.3.3
dash==4.1.0
EOF
```

- [ ] **Step 2: Verify all packages are importable**

```bash
python3 -c "
import gensim, umap, sklearn, numpy, pandas, plotly, scipy, networkx, hmmlearn, dash
print('All imports OK')
print('gensim', gensim.__version__)
print('umap', umap.__version__)
print('sklearn', sklearn.__version__)
"
```

Expected: `All imports OK` followed by version strings.

- [ ] **Step 3: Commit**

```bash
git add requirements.txt
git commit -m "chore: add requirements.txt with pinned dependencies"
```

---

### Task 6: Create README.md

**Files:**
- Create: `README.md`

- [ ] **Step 1: Create README.md**

Write the following content to `/home/maintainer/Dev/VoyMS/README.md`:

```markdown
# VoyMS — Voynich Manuscript Analysis Pipeline

Computational linguistics pipeline for the Voynich Manuscript. Trains word embeddings
on the EVA transcription and produces 57 interactive HTML analyses covering morphology,
syntax, semantics, statistics, and document structure.

---

## Prerequisites

- Python 3.10 or later
- Install dependencies: `pip install -r requirements.txt`

---

## Quick start

```bash
make all      # parse → embed → reduce → visualize (core pipeline)
make portal   # generate index.html — the searchable analysis portal
```

Open `index.html` in a browser for a searchable library of all analyses.

---

## Project layout

| Directory      | Contents |
|----------------|----------|
| `src/core/`    | Core pipeline: `parse.py` → `embed.py` → `reduce.py` → `visualize.py` |
| `src/analysis/`| 52 independent analysis scripts, each producing one or more HTML outputs |
| `src/viz/`     | Output renderers: `visualize.py`, `visualize_dash.py`, `visualize_3d.py`, `report.py`, `portal.py` |
| `src/cli/`     | Interactive tools: `neighbors.py`, `analogy_discover.py` |
| `data/`        | Generated artefacts (CSV, NPY, JSON) — created by `make parse` / `make embed` |
| `docs/`        | Design specs and implementation plans |

All scripts are run from the project root via `make`, so `data/` paths resolve correctly.

---

## Pipeline

The core pipeline must run in order:

```
make parse     →  data/sentences.json  data/metadata.csv  data/vocab.json
make embed     →  data/embeddings.npy  data/w2v.model
make embed-ft  →  data/embeddings_ft.npy  data/ft.model   (FastText, optional)
make reduce    →  data/embeddings_2d.npy
make visualize →  voynich_embeddings.html
make portal    →  index.html
```

After `make embed`, all `src/analysis/` scripts are independent and can be run in any order.

---

## Make targets

| Target | Description |
|--------|-------------|
| `all` | parse → embed → reduce → visualize |
| `parse` | Tokenise EVA transcription → sentences.json, metadata.csv |
| `embed` | Train word2vec skip-gram (64d, window=5) |
| `embed-ft` | Train FastText character-ngram embeddings |
| `reduce` | UMAP 2D projection |
| `reduce-tsne` | t-SNE 2D projection |
| `reduce-both` | Both UMAP and t-SNE |
| `reduce-3d` | UMAP 3D projection |
| `visualize` | Interactive 2D scatter (7 coloring modes) |
| `visualize-3d` | Interactive 3D scatter |
| `dash` | Dash app at http://127.0.0.1:8050 |
| `folio` | Folio-level embedding visualization |
| `report` | HTML summary dashboard |
| `portal` | Searchable HTML library (index.html) |
| `analyze` | EVA prefix/suffix pattern analysis |
| `bigrams` | Bigram frequency + heatmap + network |
| `similarity` | Pairwise cosine similarity heatmap |
| `section-vocab` | TF-IDF distinctive vocabulary per section |
| `vocab-drift` | Word frequency drift across folio windows |
| `nn-graph` | K-nearest-neighbour graph in UMAP space |
| `word-families` | Morphological word families via FastText clustering |
| `pmi` | Pointwise Mutual Information bigram analysis |
| `function-words` | Function-word candidates (initial rate × entropy) |
| `entropy-scatter` | Directional entropy scatter (prev vs next) |
| `analogy` | Morphological offset coherence |
| `char-ngrams` | EVA character n-gram analysis |
| `line-structure` | First/last word + line-length analysis |
| `positional-bigrams` | G² bigram enrichment by line zone |
| `cooccurrence` | Word co-occurrence network + communities |
| `hapax` | Zipf / Heap / hapax legomena analysis |
| `word-length` | Word-length by section / position / folio |
| `hmm` | Unsupervised HMM (K=6 latent POS-like states) |
| `word-transition` | Directed word transition probability network |
| `cluster-purity` | ARI/NMI: KMeans vs section/HMM/prefix/length |
| `context-profile` | Left/right context probability heatmap |
| `folio-drift` | Folio semantic trajectory (PCA of mean embeddings) |
| `morpheme` | EVA morpheme candidates via n-gram segmentation |
| `section-distance` | Pairwise section distance matrices (6 metrics) |
| `word-fingerprint word=<w>` | Multi-signal fingerprint card for a word |
| `word-roles` | GMM functional role clustering |
| `phonotactics` | EVA phonotactic patterns and CV shapes |
| `line-entropy` | Line-slot entropy, Jaccard, repetition rate |
| `line-clusters` | Line-embedding UMAP + KMeans section recovery |
| `lm-perplexity` | Kneser-Ney bigram LM perplexity per line |
| `embed-stability` | Bootstrap embedding stability (15 models) |
| `cross-section` | Chi² exclusivity, TF-IDF, vocabulary overlap |
| `folio-richness` | Per-folio TTR, MSTTR, hapax rate, entropy |
| `line-similarity` | Near-duplicate and exact-copy line detection |
| `paradigm-finder` | Suffix/prefix paradigm detection |
| `semantic-fields` | Hierarchical dendrogram of top-200 words |
| `entropy-rate` | Block entropy H(n) and entropy rate |
| `changepoint` | Folio change-point detection (MMD + CUSUM) |
| `topic-model` | NMF topic model (K=8) |
| `char-position-entropy` | Per-slot character entropy |
| `sif-embeddings` | SIF line embeddings |
| `word-sequence-model` | Successor entropy and boundary constraints |
| `word-burstiness` | Goh-Barabási burstiness coefficient |
| `affix-entropy` | Trie-based prefix/suffix continuation entropy |
| `folio-similarity-matrix` | Pairwise folio similarity (Ward-clustered) |
| `zipf-analysis` | Zipf / power-law MLE fit |
| `prefix-suffix-matrix` | Prefix × suffix PMI heatmap |
| `line-position-words` | G² slot affinity for line-position words |
| `cv-skeleton` | Consonant/Vowel skeleton analysis |
| `word-network-centrality` | PageRank / betweenness / degree centrality |
| `ppmi-vectors` | PPMI distributional vectors vs word2vec |
| `context-asymmetry` | Left-right context asymmetry A = H_left − H_right |
| `surprisal-map` | Per-line/folio bigram surprisal (KN LM) |
| `clean` | Remove all generated data/ and HTML files |

---

## CLI tools

```bash
# Find nearest neighbours of a word in embedding space
python3 src/cli/neighbors.py daiin

# Cluster the vocabulary into K groups
python3 src/cli/neighbors.py --cluster 8

# Vector analogy: A − B + C = ?
python3 src/cli/neighbors.py --analogy daiin chedy ol

# Semantic interpolation: N steps from A to B
python3 src/cli/neighbors.py --interpolate daiin ol 6
```

---

## Data directory

`data/` is created by the pipeline and holds all intermediate artefacts:

| File | Created by | Contents |
|------|-----------|----------|
| `sentences.json` | `make parse` | List of tokenised lines |
| `metadata.csv` | `make parse` | Line → folio/section mapping |
| `vocab.json` | `make parse` | Word → index mapping |
| `embeddings.npy` | `make embed` | word2vec vectors (V × 64) |
| `w2v.model` | `make embed` | Full gensim word2vec model |
| `embeddings_2d.npy` | `make reduce` | UMAP 2D projection |
| `embeddings_3d.npy` | `make reduce-3d` | UMAP 3D projection |
| `embeddings_ft.npy` | `make embed-ft` | FastText vectors |
| `*.csv` | various `make` targets | Per-analysis statistics |
```

- [ ] **Step 2: Verify README.md exists and has key sections**

```bash
python3 -c "
content = open('README.md').read()
sections = ['Quick start','Project layout','Pipeline','Make targets','CLI tools','Data directory']
for s in sections:
    print('OK' if s in content else 'MISSING', s)
"
```

Expected: six `OK` lines.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add README.md with pipeline guide, make target reference, CLI examples"
```

---

## Self-Review

**Spec coverage:**
- ✅ `src/core/` — 5 scripts moved (Task 1)
- ✅ `src/analysis/` — 52 scripts moved (Task 2)
- ✅ `src/viz/` + `src/cli/` — 7 scripts moved (Task 3)
- ✅ Makefile paths updated, all invocations from project root (Task 4)
- ✅ `requirements.txt` with pinned versions (Task 5)
- ✅ `README.md` with all required sections (Task 6)
- ✅ No Python source edits — only `git mv` and Makefile patch
- ✅ HTML outputs stay in root — no path changes needed

**Placeholder scan:** No TBD, no TODO. The Makefile patch script is complete. README content is fully written out.

**Type consistency:** N/A — no shared types across tasks. The patch script uses `CORE`, `VIZ`, `CLI` sets and a fallback to `'analysis'`, consistent throughout.
