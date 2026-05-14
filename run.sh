#!/usr/bin/env bash
set -e

echo "=== Voynich Embedding Pipeline ==="
echo ""

echo "[1/4] Parsing IVTFF transcript..."
python3 parse.py

echo ""
echo "[2/4] Training word2vec embeddings..."
python3 embed.py

echo ""
echo "[3/4] Running UMAP reduction..."
python3 reduce.py

echo ""
echo "[4/4] Building visualization..."
python3 visualize.py

echo ""
echo "Done. Open voynich_embeddings.html in your browser."
