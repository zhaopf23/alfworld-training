#!/usr/bin/env bash
#SBATCH --job-name=shop-lora
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH -o logs/%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${GPU_VENV:-$PWD/.venv}/bin/activate"
export GPUS=${SLURM_GPUS_ON_NODE:-${GPUS:-1}}
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
exec bash webshop/run.sh "$@"
