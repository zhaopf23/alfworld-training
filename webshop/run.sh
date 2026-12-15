#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$PWD/cache/hf}"
export PYTHONHASHSEED=17
exec python -u webshop/launch.py "$@"
