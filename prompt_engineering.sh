#!/bin/bash --login
#SBATCH -p gpuA
#SBATCH -G 1
#SBATCH -t 4-0
#SBATCH -n 8

echo "Job is using $SLURM_GPUS GPU(s) with ID(s) $CUDA_VISIBLE_DEVICES and $SLURM_NTASKS CPU core(s)"

module purge
module load libs/cuda/12.8.1

# ── Step 1: Build the environment ───────────────────────────────────────────
source batch_environment.sh ontology batch_ontology

# ── Step 2: Activate environment ────────────────────────────────────────────
conda activate batch_ontology

# ── Step 3: Fix ML stack conflicts ──────────────────────────────────────────
echo "==> Fixing ML stack dependency conflicts..."
pip install \
  "transformers" \
  "sentence-transformers" \
  "huggingface-hub>=1.3.0,<2.0.0" \
  "datasets" \
  "fsspec<=2026.7.0" \
  "tokenizers" \
  "accelerate"

# ── Step 4: Run all Python scripts ──────────────────────────────────────────
echo "==> Running prompt_engineering.py (qwen3)..."
python prompt_engineering.py --model qwen3

echo "==> Running prompt_engineering.py (phi3)..."
python prompt_engineering.py --model phi3

echo "==> Running prompt_engineering.py (phi4)..."
python prompt_engineering.py --model phi4

echo "==> Running prompt_engineering.py (gemma4)..."
python prompt_engineering.py --model gemma4

# ── Step 5: Remove environment after ALL scripts finish ─────────────────────
echo "==> All scripts done. Removing environment: batch_ontology..."
conda deactivate
conda env remove -n batch_ontology --yes \
  && echo "==> Removed: batch_ontology" \
  || echo "==> WARNING: Could not remove batch_ontology"

echo "==> Job complete."