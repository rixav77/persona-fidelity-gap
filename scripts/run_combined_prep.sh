#!/bin/bash
# Combined dataset prep: encode text, construct pairs, train UserForge, extract embeddings, synthetic.
# Long-running (~7-12 hours total). Use one GPU allocation.
set -e

CATEGORY="Combined"
ALIGN_PYTHON="/home/shivank_g/anaconda3/envs/venv-align/bin/python"
WORKDIR="/home/shivank_g/projects/human-persona-alignment"

cd "$WORKDIR"
mkdir -p logs

LOG_TAG="combined_prep_$(date +%Y%m%d_%H%M%S)"
echo "Log tag: $LOG_TAG"

# 0. Build combined parquet (skip if exists)
if [ ! -f "data/categories/Combined_5core_extended.parquet" ]; then
    echo "[Step 0] Building combined parquet..."
    $ALIGN_PYTHON scripts/00_build_combined.py
fi

# 1. Encode text (review + items) -> ~45-60 min
if [ ! -f "data/embeddings/Combined_item_embs.npy" ]; then
    echo ""; echo "[Step 1] Encoding text for Combined (~45-60 min)..."
    $ALIGN_PYTHON scripts/03_encode_text.py --category Combined
fi

# 2. Construct pairs -> ~30-40 min
if [ ! -f "data/embeddings/Combined_pairs_train.parquet" ]; then
    echo ""; echo "[Step 2] Constructing pairs for Combined (~30-40 min)..."
    $ALIGN_PYTHON scripts/04_construct_pairs.py --category Combined
fi

# 3. Train UserForge model -> ~5-8 hours
if [ ! "$(ls -A checkpoints/Combined 2>/dev/null)" ]; then
    echo ""; echo "[Step 3] Training UserForge on Combined (~5-8 hours)..."
    $ALIGN_PYTHON scripts/05_train_embeddings.py \
        --config configs/default.yaml \
        --category Combined \
        --gpu 0
fi

# 4. Extract user embeddings + prototype vectors
if [ ! -f "data/embeddings/Combined_user_embeddings.npy" ]; then
    echo ""; echo "[Step 4] Extracting user embeddings..."
    CHECKPOINT=$($ALIGN_PYTHON -c "
import re
from pathlib import Path
ckpts = list(Path('checkpoints/Combined').rglob('*.ckpt'))
def get_acc(p):
    m = re.search(r'acc=([0-9]+\.[0-9]+)', str(p))
    return float(m.group(1)) if m else 0.0
print(str(max(ckpts, key=get_acc)))
")
    echo "Using checkpoint: $CHECKPOINT"
    $ALIGN_PYTHON scripts/06_extract_embeddings.py --category Combined --checkpoint "$CHECKPOINT"
fi

# 5. Generate synthetic users
if [ ! -f "data/synthetic/Combined/dirichlet_embeddings.npy" ]; then
    echo ""; echo "[Step 5] Generating synthetic users for Combined..."
    $ALIGN_PYTHON scripts/07_generate_synthetic.py --category Combined --n_synth 500
fi

echo ""
echo "============================================"
echo "Combined prep complete!"
echo "Ready for grounded pipeline runs (Llama + Qwen on Combined)."
echo "============================================"
