#!/bin/bash
set -e

CATEGORY="Musical_Instruments"
MODEL="meta-llama/Llama-3.1-8B-Instruct"
MODEL_SHORT="Llama-3.1-8B-Instruct"
API_PORT=10000
API_BASE="http://localhost:${API_PORT}/v1"
VLLM_PYTHON="/home/shivank_g/anaconda3/envs/vllm_serve/bin/python"
ALIGN_PYTHON="/home/shivank_g/anaconda3/envs/venv-align/bin/python"
WORKDIR="/home/shivank_g/projects/human-persona-alignment"

cd "$WORKDIR"

echo "============================================"
echo "Grounded Fidelity Gap Pipeline"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "============================================"

# Step 0: Start vLLM server in background
echo ""
echo "[Step 0] Starting vLLM server on port ${API_PORT}..."
$VLLM_PYTHON -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port $API_PORT \
    --dtype half \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.70 \
    &> logs/vllm_grounded.log &
VLLM_PID=$!
echo "vLLM PID: $VLLM_PID"

# Wait for server to be ready
echo "Waiting for vLLM server..."
for i in $(seq 1 300); do
    if curl -s "${API_BASE}/models" | grep -q "model"; then
        echo "vLLM server ready after ${i}s"
        break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "ERROR: vLLM server died. Check logs/vllm_grounded.log"
        exit 1
    fi
    sleep 1
done

# Verify server
curl -s "${API_BASE}/models" | python3 -m json.tool || { echo "vLLM not responding"; exit 1; }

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

# Kill vLLM — no longer needed
echo ""
echo "Shutting down vLLM server..."
kill $VLLM_PID 2>/dev/null || true
wait $VLLM_PID 2>/dev/null || true
echo "vLLM server stopped"

# Step 3: Embed grounded personas (uses GPU directly)
echo ""
echo "[Step 3] Embedding grounded personas with optimize method..."
$ALIGN_PYTHON scripts/10_embed_personas.py \
    --category "$CATEGORY" \
    --strategies grounded \
    --method optimize \
    --ratings_file "data/personas/ratings/ssr_ratings_${MODEL_SHORT}_grounded.parquet" \
    --device cuda

# Step 4: Compute paired grounded fidelity metrics
echo ""
echo "[Step 4] Computing paired grounded fidelity metrics..."
$ALIGN_PYTHON scripts/11b_compute_grounded_fidelity.py \
    --category "$CATEGORY"

# Step 5: Compute distributional fidelity metrics
echo ""
echo "[Step 5] Computing distributional fidelity metrics..."
$ALIGN_PYTHON scripts/11_compute_fidelity.py \
    --category "$CATEGORY"

# Step 6: Visualize
echo ""
echo "[Step 6] Generating visualizations..."
$ALIGN_PYTHON scripts/12_visualize_fidelity.py \
    --category "$CATEGORY"

echo ""
echo "============================================"
echo "Pipeline complete!"
echo "Results: results/${CATEGORY}/"
echo "============================================"
