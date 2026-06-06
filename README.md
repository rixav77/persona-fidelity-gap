# The Persona Fidelity Gap

**Behaviorally Grounded LLM Personas Still Compress Real-User Preference Diversity**

ICML 2025 · Pluralistic Alignment Workshop

[[`Paper`](paper/main.pdf)] [[`BibTeX`](#citation)]

---

We measure how faithfully LLM-generated personas reproduce the distribution of real human preferences. We learn a low-dimensional preference embedding for ~268K Amazon Reviews users via a multi-prototype Bradley-Terry encoder (**UserForge**), then embed LLM personas in the same space through a Semantic Similarity Rating (SSR) protocol. Even behaviorally grounded personas — seeded from a real user's purchase history — recover only **4.6–9.4% of real-user neighborhoods** (PRDC Coverage) despite strong item-level rank accuracy (0.72–0.85). Local fidelity does not buy global preference coverage.

![Method overview](paper/images/diag-1.png)

---

## Results

Results are reported across four Amazon product splits (Musical Instruments, Software, Video Games, Combined) and two LLMs (Llama-3.1-8B-Instruct, Qwen3-4B-Instruct).

Numbers from Table 1 & 2 of the paper (Combined split / across 4 splits × 2 LLMs):

| Condition | Coverage ↑ | Intra-group Cosine ↓ | FGI-Coverage ↓ |
|-----------|:---------:|:-------------------:|:--------------:|
| Real subsample (ceiling) | ~98.6% | 0.56–0.68† | 0.00 |
| Dirichlet synthetic | ~88.6% | ~0.82 | ~0.10 |
| GMM synthetic | ~53.6% | ~0.71 | ~0.46 |
| LLM free-form (demographic) | 0% | ~0.98 | ~1.00 |
| LLM free-form (backstory) | 0% | ~0.99 | ~1.00 |
| **LLM grounded** | **4.6–9.4%** | **0.94–0.99** | **0.91–0.95** |

† Matched intra-real cosine across splits; full pool ≈ 0.70. Rank accuracy for grounded personas: **0.72–0.85** (item-level). Per-user rating correlation: **0.57–0.84**.

<p float="left">
  <img src="paper/images/fig_umap_combined.png" width="48%" />
  <img src="paper/images/fig_coverage_homogeneity.png" width="48%" />
</p>

Full per-split metrics and figures are in `results/<category>/<model>/`.

---

## Repository Structure

```
.
├── configs/default.yaml          # UserForge encoder hyperparameters (K=4, d=128)
├── scripts/
│   ├── 00_build_combined.py      # Merge MI + VG + SW into Combined split
│   ├── 03_encode_text.py         # Sentence-embed all items and reviews
│   ├── 04_construct_pairs.py     # Build BPR training pairs
│   ├── 05_train_embeddings.py    # Train UserForge multi-prototype encoder
│   ├── 06_extract_embeddings.py  # Extract frozen user embeddings (128-d)
│   ├── 07_generate_synthetic.py  # Dirichlet / GMM / prototype baselines
│   ├── 08_generate_personas.py   # Free-form LLM persona generation
│   ├── 08b_generate_grounded_personas.py  # Grounded persona generation
│   ├── 09_collect_ssr.py         # SSR: personas rate 100 stratified probe items
│   ├── 10_embed_personas.py      # Embed personas via BPR optimization
│   ├── 11_compute_fidelity.py    # FPD, MMD, SWD, Coverage, FGI
│   ├── 11b_compute_grounded_fidelity.py   # Paired metrics (cosine, rank-acc)
│   ├── 12_visualize_fidelity.py  # UMAP + bar charts
│   └── run_grounded_pipeline_v3.sh        # End-to-end grounded pipeline
├── src/
│   ├── embeddings/               # UserForge encoder (PyTorch Lightning)
│   ├── fidelity/                 # Metrics, SSR protocol, persona embedder
│   └── synthetic/                # Dirichlet, GMM, prototype samplers
├── paper/                        # LaTeX source + compiled PDF
│   ├── main.tex / main.pdf
│   ├── sections/
│   └── images/
├── results/                      # JSON metrics + figures per split/model
└── requirements.txt
```

---

## Setup

```bash
conda create -n persona-fidelity python=3.11
conda activate persona-fidelity
pip install -r requirements.txt
```

**Data**: Download Amazon Reviews 2023 (5-core) from [McAuley Lab](https://amazon-reviews-2023.github.io/). Place per-category parquets at `data/categories/<Category>_5core_extended.parquet`.

**Models**: We use `meta-llama/Llama-3.1-8B-Instruct` and `Qwen/Qwen3-4B-Instruct`, served via [vLLM](https://github.com/vllm-project/vllm).

---

## Running the Pipeline

### 1. Train UserForge and extract embeddings

```bash
# Encode item/review text with sentence-transformers
python scripts/03_encode_text.py --category Musical_Instruments

# Build BPR training pairs
python scripts/04_construct_pairs.py --category Musical_Instruments

# Train the multi-prototype Bradley-Terry encoder
python scripts/05_train_embeddings.py --config configs/default.yaml --category Musical_Instruments

# Extract 128-d user embeddings
python scripts/06_extract_embeddings.py --category Musical_Instruments --checkpoint <ckpt_path>

# Generate synthetic baselines (Dirichlet, GMM, prototype)
python scripts/07_generate_synthetic.py --category Musical_Instruments --n_synth 500
```

### 2. Generate LLM personas and embed via SSR

```bash
# Start vLLM server
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B-Instruct --port 10000

# Free-form personas (demographic + backstory conditions)
python scripts/08_generate_personas.py \
    --category Musical_Instruments \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --api_base http://localhost:10000/v1

# Grounded personas (seeded from real user purchase history)
python scripts/08b_generate_grounded_personas.py \
    --category Musical_Instruments \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --api_base http://localhost:10000/v1 \
    --n_users 500 --min_reviews 10

# SSR: have personas rate 100 probe items, then optimize mixture weights
python scripts/09_collect_ssr.py \
    --category Musical_Instruments \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --api_base http://localhost:10000/v1

python scripts/10_embed_personas.py \
    --category Musical_Instruments --method optimize
```

### 3. Compute fidelity metrics

```bash
# Distributional metrics: FPD, MMD, SWD, PRDC Coverage, FGI
python scripts/11_compute_fidelity.py --category Musical_Instruments

# Paired metrics for grounded condition (cosine distance, rank accuracy)
python scripts/11b_compute_grounded_fidelity.py --category Musical_Instruments

# UMAP and bar-chart visualizations
python scripts/12_visualize_fidelity.py --category Musical_Instruments
```

Or run the full grounded pipeline end-to-end:

```bash
bash scripts/run_grounded_pipeline_v3.sh Musical_Instruments 10000 \
    meta-llama/Llama-3.1-8B-Instruct
```

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{personafidelitygap2025,
  title     = {The Persona Fidelity Gap: Behaviorally Grounded {LLM} Personas
               Still Compress Real-User Preference Diversity},
  author    = {Anonymous Authors},
  booktitle = {ICML 2025 Workshop on Pluralistic Alignment},
  year      = {2025},
}
```
