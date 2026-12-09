#!/usr/bin/env bash
# Usage: CUDA_VISIBLE_DEVICES=0 kit_rl/run.sh nft --reward shaped --seed 31
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Assign a single idle GPU}"
export PYTHONPATH=/scratch/ksh/cache/menu-pkgs
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so.525.147.05
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /root/venvs/flextok_pilot/bin/python -u kit_rl/train_rl.py "$@"
