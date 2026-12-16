#!/usr/bin/env bash
#SBATCH -J ws-grpo5
#SBATCH -p gpu_4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=ws-grpo5-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${WS_SOURCE:?set WS_SOURCE}" "${MODEL_PATH_1_5B:?set MODEL_PATH_1_5B}"
out="${WS_OUTPUT:-$PWD/work/webshop4090/${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}}"
echo "Output: $out"
exec python -u experiments/webshop4090/pilot.py "$WS_SOURCE" "$MODEL_PATH_1_5B" "$out" "$@"
