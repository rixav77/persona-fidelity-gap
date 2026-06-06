#!/bin/bash
# Parametrized grounded fidelity pipeline.
# Usage:
#   CUDA_VISIBLE_DEVICES=<gpu> bash scripts/run_grounded_pipeline_v2.sh <CATEGORY> <PORT> [<MODEL>]
# Example:
#   CUDA_VISIBLE_DEVICES=2 bash scripts/run_grounded_pipeline_v2.sh Video_Games 10001
#   CUDA_VISIBLE_DEVICES=3 bash scripts/run_grounded_pipeline_v2.sh Software 10002 Qwen/Qwen3-4B-Instruct-2507
set -e

CATEGORY="${1:?Usage: $0 <CATEGORY> <PORT> [<MODEL>]}"
API_PORT="${2:?Usage: $0 <CATEGORY> <PORT> [<MODEL>]}"
MODEL="${3:-meta-llama/Llama-3.1-8B-Instruct}"
MODEL_SHORT="${MODEL##*/}"
API_BASE="http://localhost:${API_PORT}/v1"
VLLM_PYTHON="/home/shivank_g/anaconda3/envs/vllm_serve/bin/python"
ALIGN_PYTHON="/home/shivank_g/anaconda3/envs/venv-align/bin/python"
WORKDIR="/home/shivank_g/projects/human-persona-alignment"

cd "$WORKDIR"
mkdir -p logs

LOG_TAG="${CATEGORY}_$(date +%Y%m%d_%H%M%S)"

echo "============================================"
echo "Grounded Fidelity Pipeline: ${CATEGORY}"
echo "Model: ${MODEL} (short: ${MODEL_SHORT})"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-all}"
echo "Port: ${API_PORT}"
echo "Log tag: ${LOG_TAG}"
echo "============================================"

# Auto-discover best checkpoint by validation accuracy
CHECKPOINT=$($ALIGN_PYTHON -c "
import re
from pathlib import Path
ckpts = list(Path('checkpoints/${CATEGORY}').rglob('*.ckpt'))
def get_acc(p):
    m = re.search(r'acc=([0-9]+\.[0-9]+)', str(p))
    return float(m.group(1)) if m else 0.0
print(str(max(ckpts, key=get_acc)))
")
echo "Using checkpoint: $CHECKPOINT"

# ============================================
# PHASE A: One-time prep
# ============================================

if [ ! -f "data/embeddings/${CATEGORY}_item_embs.npy" ]; then
    echo ""
    echo "[Prep 1/4] Encoding text (reviews + items)..."
    $ALIGN_PYTHON scripts/03_encode_text.py --category "$CATEGORY"
else
    echo ""
    echo "[Prep 1/4] Text embeddings already exist - skipping"
fi

if [ ! -f "data/embeddings/${CATEGORY}_pairs_train.parquet" ]; then
    echo ""
    echo "[Prep 2/4] Constructing pairs..."
    $ALIGN_PYTHON scripts/04_construct_pairs.py --category "$CATEGORY"
else
    echo ""
    echo "[Prep 2/4] Pairs already exist - skipping"
fi

if [ ! -f "data/embeddings/${CATEGORY}_user_embeddings.npy" ]; then
    echo ""
    echo "[Prep 3/4] Extracting user embeddings from checkpoint..."
    $ALIGN_PYTHON scripts/06_extract_embeddings.py \
        --category "$CATEGORY" \
        --checkpoint "$CHECKPOINT"
else
    echo ""
    echo "[Prep 3/4] User embeddings already exist - skipping"
fi

if [ ! -f "data/synthetic/${CATEGORY}/dirichlet_embeddings.npy" ]; then
    echo ""
    echo "[Prep 4/4] Generating synthetic users..."
    $ALIGN_PYTHON scripts/07_generate_synthetic.py --category "$CATEGORY" --n_synth 500
else
    echo ""
    echo "[Prep 4/4] Synthetic users already exist - skipping"
fi

# ============================================
# PHASE B: Grounded pipeline
# ============================================

# Step 0: Start vLLM server in background
echo ""
echo "[Step 0] Starting vLLM server on port ${API_PORT}..."
$VLLM_PYTHON -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port $API_PORT \
    --dtype half \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.70 \
    &> "logs/vllm_${LOG_TAG}.log" &
VLLM_PID=$!
echo "vLLM PID: $VLLM_PID (log: logs/vllm_${LOG_TAG}.log)"

trap "echo 'Cleaning up vLLM...'; kill $VLLM_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null; true" EXIT

echo "Waiting for vLLM server..."
for i in $(seq 1 300); do
    if curl -s "${API_BASE}/models" | grep -q "model"; then
        echo "vLLM server ready after ${i}s"
        break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "ERROR: vLLM server died. Check logs/vllm_${LOG_TAG}.log"
        exit 1
    fi
    sleep 1
done

curl -s "${API_BASE}/models" | python3 -m json.tool > /dev/null || { echo "vLLM not responding"; exit 1; }

# Step 1: Generate grounded personas
echo ""
echo "[Step 1] Generating grounded personas..."
$ALIGN_PYTHON scripts/08b_generate_grounded_personas.py \
    --category "$CATEGORY" \
    --model "$MODEL" \
    --backend api \
    --api_base "$API_BASE" \
    --n_users 500 \
    --min_reviews 10 \
    --seed 42

# Step 2: Collect SSR ratings
echo ""
echo "[Step 2] Collecting SSR ratings for grounded personas..."
$ALIGN_PYTHON scripts/09_collect_ssr.py \
    --category "$CATEGORY" \
    --model "$MODEL" \
    --backend api \
    --api_base "$API_BASE" \
    --strategies grounded \
    --out_suffix _grounded

# Kill vLLM — frees GPU for embedding step
echo ""
echo "Shutting down vLLM server..."
kill $VLLM_PID 2>/dev/null || true
wait $VLLM_PID 2>/dev/null || true
trap - EXIT
echo "vLLM server stopped"

# Step 3: Embed grounded personas (uses GPU directly)
echo ""
echo "[Step 3] Embedding grounded personas with optimize method..."
$ALIGN_PYTHON scripts/10_embed_personas.py \
    --category "$CATEGORY" \
    --model_short "$MODEL_SHORT" \
    --strategies grounded \
    --method optimize \
    --ratings_file "data/personas/ratings/ssr_ratings_${CATEGORY}_${MODEL_SHORT}_grounded.parquet" \
    --device cuda

# Step 4: Compute paired grounded fidelity metrics
echo ""
echo "[Step 4] Computing paired grounded fidelity metrics..."
$ALIGN_PYTHON scripts/11b_compute_grounded_fidelity.py \
    --category "$CATEGORY" --model_short "$MODEL_SHORT"

# Step 5: Compute distributional fidelity metrics
echo ""
echo "[Step 5] Computing distributional fidelity metrics..."
$ALIGN_PYTHON scripts/11_compute_fidelity.py \
    --category "$CATEGORY" --model_short "$MODEL_SHORT"

# Step 6: Visualize
echo ""
echo "[Step 6] Generating visualizations..."
$ALIGN_PYTHON scripts/12_visualize_fidelity.py \
    --category "$CATEGORY" --model_short "$MODEL_SHORT"

echo ""
echo "============================================"
echo "Pipeline complete!"
echo "Results: results/${CATEGORY}/"
echo "============================================"
