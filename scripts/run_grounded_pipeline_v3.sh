#!/bin/bash
# Grounded fidelity pipeline (v3 — supports Combined dataset and category_label).
#
# Usage:
#   bash scripts/run_grounded_pipeline_v3.sh <CATEGORY> <PORT> <MODEL> [<CATEGORY_LABEL>]
#
# For singles (auto-derives label from CATEGORY):
#   bash scripts/run_grounded_pipeline_v3.sh Video_Games 10001 meta-llama/Llama-3.1-8B-Instruct
#
# For combined (override label, enable per-item category in profile):
#   COMBINED_PROFILE=1 bash scripts/run_grounded_pipeline_v3.sh Combined 10010 \
#       meta-llama/Llama-3.1-8B-Instruct "Musical Instruments, Video Games, and Software"
set -e

CATEGORY="${1:?Usage: $0 <CATEGORY> <PORT> <MODEL> [<CATEGORY_LABEL>]}"
API_PORT="${2:?Usage: $0 <CATEGORY> <PORT> <MODEL> [<CATEGORY_LABEL>]}"
MODEL="${3:?Usage: $0 <CATEGORY> <PORT> <MODEL> [<CATEGORY_LABEL>]}"
CATEGORY_LABEL="${4:-${CATEGORY//_/ }}"

MODEL_SHORT="${MODEL##*/}"
API_BASE="http://localhost:${API_PORT}/v1"
VLLM_PYTHON="/home/shivank_g/anaconda3/envs/vllm_serve/bin/python"
ALIGN_PYTHON="/home/shivank_g/anaconda3/envs/venv-align/bin/python"
WORKDIR="/home/shivank_g/projects/human-persona-alignment"
SHOW_PER_ITEM_FLAG=""
if [ "${COMBINED_PROFILE:-0}" = "1" ]; then
    SHOW_PER_ITEM_FLAG="--show_per_item_category"
fi

cd "$WORKDIR"
mkdir -p logs

LOG_TAG="${CATEGORY}_${MODEL_SHORT}_$(date +%Y%m%d_%H%M%S)"

echo "============================================"
echo "Grounded Fidelity Pipeline v3"
echo "  Category:       ${CATEGORY}"
echo "  Category label: '${CATEGORY_LABEL}'"
echo "  Model:          ${MODEL}"
echo "  Model short:    ${MODEL_SHORT}"
echo "  Port:           ${API_PORT}"
echo "  GPU:            ${CUDA_VISIBLE_DEVICES:-all}"
echo "  Per-item cat:   ${SHOW_PER_ITEM_FLAG:-(off)}"
echo "  Log tag:        ${LOG_TAG}"
echo "============================================"

# Auto-discover best checkpoint by validation accuracy
CHECKPOINT=$($ALIGN_PYTHON -c "
import re
from pathlib import Path
ckpts = list(Path('checkpoints/${CATEGORY}').rglob('*.ckpt'))
if not ckpts:
    raise SystemExit('No checkpoints found for ${CATEGORY}')
def get_acc(p):
    m = re.search(r'acc=([0-9]+\.[0-9]+)', str(p))
    return float(m.group(1)) if m else 0.0
print(str(max(ckpts, key=get_acc)))
")
echo "Using checkpoint: $CHECKPOINT"

# ============================================
# PHASE A: One-time prep (skipped if files exist)
# ============================================

if [ ! -f "data/embeddings/${CATEGORY}_item_embs.npy" ]; then
    echo ""; echo "[Prep 1/4] Encoding text..."
    $ALIGN_PYTHON scripts/03_encode_text.py --category "$CATEGORY"
else
    echo ""; echo "[Prep 1/4] Text embeddings already exist - skipping"
fi

if [ ! -f "data/embeddings/${CATEGORY}_pairs_train.parquet" ]; then
    echo ""; echo "[Prep 2/4] Constructing pairs..."
    $ALIGN_PYTHON scripts/04_construct_pairs.py --category "$CATEGORY"
else
    echo ""; echo "[Prep 2/4] Pairs already exist - skipping"
fi

if [ ! -f "data/embeddings/${CATEGORY}_user_embeddings.npy" ]; then
    echo ""; echo "[Prep 3/4] Extracting user embeddings..."
    $ALIGN_PYTHON scripts/06_extract_embeddings.py --category "$CATEGORY" --checkpoint "$CHECKPOINT"
else
    echo ""; echo "[Prep 3/4] User embeddings already exist - skipping"
fi

if [ ! -f "data/synthetic/${CATEGORY}/dirichlet_embeddings.npy" ]; then
    echo ""; echo "[Prep 4/4] Generating synthetic users..."
    $ALIGN_PYTHON scripts/07_generate_synthetic.py --category "$CATEGORY" --n_synth 500
else
    echo ""; echo "[Prep 4/4] Synthetic users already exist - skipping"
fi

# ============================================
# PHASE B: Grounded pipeline
# ============================================

echo ""; echo "[Step 0] Starting vLLM server on port ${API_PORT}..."
$VLLM_PYTHON -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --port $API_PORT \
    --dtype half --max-model-len 4096 --gpu-memory-utilization 0.70 \
    &> "logs/vllm_${LOG_TAG}.log" &
VLLM_PID=$!
echo "vLLM PID: $VLLM_PID (log: logs/vllm_${LOG_TAG}.log)"

trap "echo 'Cleaning up vLLM...'; kill $VLLM_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null; true" EXIT

echo "Waiting for vLLM server..."
for i in $(seq 1 300); do
    if curl -s "${API_BASE}/models" | grep -q "model"; then
        echo "vLLM server ready after ${i}s"; break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "ERROR: vLLM server died. Check logs/vllm_${LOG_TAG}.log"; exit 1
    fi
    sleep 1
done
curl -s "${API_BASE}/models" | python3 -m json.tool > /dev/null || { echo "vLLM not responding"; exit 1; }

echo ""; echo "[Step 1] Generating grounded personas..."
$ALIGN_PYTHON scripts/08b_generate_grounded_personas.py \
    --category "$CATEGORY" --model "$MODEL" \
    --backend api --api_base "$API_BASE" \
    --n_users 500 --min_reviews 10 --seed 42 \
    --category_label "$CATEGORY_LABEL" $SHOW_PER_ITEM_FLAG

echo ""; echo "[Step 2] Collecting SSR ratings..."
$ALIGN_PYTHON scripts/09_collect_ssr.py \
    --category "$CATEGORY" --model "$MODEL" \
    --backend api --api_base "$API_BASE" \
    --strategies grounded --out_suffix _grounded \
    --category_label "$CATEGORY_LABEL"

echo ""; echo "Shutting down vLLM server..."
kill $VLLM_PID 2>/dev/null || true
wait $VLLM_PID 2>/dev/null || true
trap - EXIT
echo "vLLM server stopped"

echo ""; echo "[Step 3] Embedding grounded personas (optimize)..."
$ALIGN_PYTHON scripts/10_embed_personas.py \
    --category "$CATEGORY" --model_short "$MODEL_SHORT" \
    --strategies grounded --method optimize \
    --ratings_file "data/personas/ratings/ssr_ratings_${CATEGORY}_${MODEL_SHORT}_grounded.parquet" \
    --device cuda

echo ""; echo "[Step 4] Computing paired grounded fidelity metrics..."
$ALIGN_PYTHON scripts/11b_compute_grounded_fidelity.py \
    --category "$CATEGORY" --model_short "$MODEL_SHORT"

echo ""; echo "[Step 5] Computing distributional fidelity metrics..."
$ALIGN_PYTHON scripts/11_compute_fidelity.py \
    --category "$CATEGORY" --model_short "$MODEL_SHORT"

echo ""; echo "[Step 6] Generating visualizations..."
$ALIGN_PYTHON scripts/12_visualize_fidelity.py \
    --category "$CATEGORY" --model_short "$MODEL_SHORT"

echo ""
echo "============================================"
echo "Pipeline complete!"
echo "Results: results/${CATEGORY}/${MODEL_SHORT}/"
echo "============================================"
