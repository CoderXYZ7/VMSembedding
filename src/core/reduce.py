"""
Reduce 64-dim word embeddings to 2D/3D for visualization.

Supports UMAP (default), t-SNE, and FastText embeddings.

Usage:
  python3 reduce.py              # UMAP 2D on word2vec (default)
  python3 reduce.py --tsne       # t-SNE 2D on word2vec
  python3 reduce.py --both       # run both UMAP and t-SNE 2D
  python3 reduce.py --ft         # UMAP 2D on FastText embeddings
  python3 reduce.py --3d         # UMAP 3D on word2vec (for visualize_3d.py)

Inputs:  data/embeddings.npy, data/embeddings_ft.npy (if --ft)
Outputs: data/embeddings_2d.npy          (UMAP 2D word2vec)
         data/embeddings_2d_tsne.npy     (t-SNE 2D word2vec, optional)
         data/embeddings_2d_ft.npy       (UMAP 2D FastText, optional)
         data/embeddings_3d.npy          (UMAP 3D word2vec, optional)
"""

import sys
import numpy as np
import umap
from sklearn.manifold import TSNE
from pathlib import Path

DATA = Path("data")

UMAP_PARAMS    = dict(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
UMAP_3D_PARAMS = dict(n_components=3, n_neighbors=15, min_dist=0.1, random_state=42)
TSNE_PARAMS    = dict(n_components=2, perplexity=40, max_iter=1000,
                      learning_rate="auto", init="pca", random_state=42)


def run_umap(embeddings: np.ndarray, suffix: str = "") -> np.ndarray:
    print(f"Running UMAP 2D (n_neighbors={UMAP_PARAMS['n_neighbors']}, "
          f"min_dist={UMAP_PARAMS['min_dist']})…")
    reducer = umap.UMAP(**UMAP_PARAMS)
    coords = reducer.fit_transform(embeddings).astype(np.float32)
    out = DATA / f"embeddings_2d{suffix}.npy"
    np.save(out, coords)
    print(f"  UMAP 2D {coords.shape} → {out}")
    return coords


def run_umap_3d(embeddings: np.ndarray) -> np.ndarray:
    print(f"Running UMAP 3D (n_neighbors={UMAP_3D_PARAMS['n_neighbors']}, "
          f"min_dist={UMAP_3D_PARAMS['min_dist']})…")
    reducer = umap.UMAP(**UMAP_3D_PARAMS)
    coords = reducer.fit_transform(embeddings).astype(np.float32)
    out = DATA / "embeddings_3d.npy"
    np.save(out, coords)
    print(f"  UMAP 3D {coords.shape} → {out}")
    return coords


def run_tsne(embeddings: np.ndarray, suffix: str = "") -> np.ndarray:
    print(f"Running t-SNE 2D (perplexity={TSNE_PARAMS['perplexity']}, "
          f"max_iter={TSNE_PARAMS['max_iter']})…")
    tsne = TSNE(**TSNE_PARAMS)
    coords = tsne.fit_transform(embeddings).astype(np.float32)
    out = DATA / f"embeddings_2d{suffix}_tsne.npy"
    np.save(out, coords)
    print(f"  t-SNE 2D {coords.shape} → {out}")
    return coords


def main():
    args = set(sys.argv[1:])
    do_tsne  = "--tsne" in args or "--both" in args
    do_umap  = "--tsne" not in args
    do_3d    = "--3d"   in args
    use_ft   = "--ft"   in args

    emb_file = DATA / ("embeddings_ft.npy" if use_ft else "embeddings.npy")
    suffix   = "_ft" if use_ft else ""

    embeddings = np.load(emb_file)
    print(f"Loaded {'FastText' if use_ft else 'word2vec'} embeddings: {embeddings.shape}")

    if do_3d:
        run_umap_3d(embeddings)
    else:
        if do_umap:
            run_umap(embeddings, suffix)
        if do_tsne:
            run_tsne(embeddings, suffix)


if __name__ == "__main__":
    main()
