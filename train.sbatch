#!/usr/bin/env bash
#SBATCH -J alf-readme
#SBATCH -p gpu_4090
#SBATCH --gpus=1
#SBATCH -c 6
#SBATCH -t 23:50:00
#SBATCH --array=0-1%2
#SBATCH -o logs/%x-%A_%a.log
set -euo pipefail
umask 077

root="$SLURM_SUBMIT_DIR"
cd "$root"
source .venv/bin/activate
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
bundle="$root"
export ALF_WORK="$bundle/work"
export ALFWORLD_DATA="$ALF_WORK/alfworld"
scratch_parent="${SLURM_TMPDIR:-/tmp}"
test -d "$scratch_parent" || scratch_parent=/tmp
export TMPDIR
TMPDIR=$(mktemp -d "$scratch_parent/alfs.${SLURM_JOB_ID}.XXXXXX")
export RAY_TMPDIR="$TMPDIR"
printf 'Node-local temporary directory %s\n' "$TMPDIR"
df -h "$TMPDIR"
export RAY_CPUS="${SLURM_CPUS_PER_TASK:?}"
export ALF_WORKER_CPUS=0.025 ALF_PARAM_OFFLOAD=False ALF_OPTIMIZER_OFFLOAD=True
export HF_HOME="$root/cache/hf" XDG_CACHE_HOME="$root/cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UPDATES=2 SAVE_FREQ=1 GEN_BATCH=2 GPUS=1 ALFWORLD_ARCHIVE_ADAPTERS=1

export RAY_ADDRESS=local OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$bundle/research/verl-agent-study"
cd "$bundle"
if [[ "$SLURM_ARRAY_TASK_ID" == 2 ]]; then
    exec python -u tools/long_eval.py run valid_seen --batch 2 --output "$ALF_WORK/eval/base-seen"
fi
methods=(grpo gigpo grpo gigpo grpo gigpo)
seeds=(17 17 29 29 43 43)
method=${methods[$SLURM_ARRAY_TASK_ID]}
seed=${seeds[$SLURM_ARRAY_TASK_ID]}
echo "Formal training method=$method seed=$seed updates=$UPDATES node=$(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cd "$bundle"
mkdir -p "$ALF_WORK/schedules"
(
    flock -x 9
    schedule="$ALF_WORK/schedules/seed-$seed-$UPDATES.json"
    if [[ ! -s "$schedule" ]]; then
        python -u tools/long_schedule.py "$seed" --updates "$UPDATES"
    fi
    sha256sum "$schedule"
) 9>"$ALF_WORK/schedules/seed-$seed-$UPDATES.lock"
bash tools/long_baseline.sh "$method" "$seed"
result="$ALF_WORK/runs/$method-seed$seed-steps$UPDATES"
test -s "$result/adapters/global_step_$UPDATES/adapter_model.safetensors"
touch "$result/.complete"
