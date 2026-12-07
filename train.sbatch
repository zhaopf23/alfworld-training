#!/usr/bin/env bash
#SBATCH -J llm-smoke
#SBATCH -p gpu_4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH -c 24
#SBATCH -t 03:00:00
#SBATCH --array=0-5%1
#SBATCH -o logs/%x-%A_%a.log
set -euo pipefail
umask 077

dry_run=0
if [[ "${1:-}" == --dry-run ]]; then
    bundle=$(cd "$(dirname "$0")" && pwd)
    dry_run=1
    task=${2:-0}
else
    # Slurm spools the batch script, so its path need not be the repository path.
    bundle=${SLURM_SUBMIT_DIR:?Submit from the repository root}
    task=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
fi
if [[ ! "$task" =~ ^[0-5]$ ]]; then echo "Array index must be 0–5." >&2; exit 2; fi
cd "$bundle"
if [[ "${UPDATES:-2}" != 2 ]]; then echo "train.sbatch requires UPDATES=2." >&2; exit 2; fi
if [[ "${GPUS:-2}" != 2 ]]; then echo "train.sbatch requires GPUS=2." >&2; exit 2; fi
export UPDATES=2 GPUS=2
envs=(webshop webshop webshop webshop alfworld alfworld)
sizes=(1.5b 1.5b 7b 7b 7b 7b)
methods=(grpo gigpo grpo gigpo grpo gigpo)
environment=${envs[$task]}
export MODEL_SIZE=${sizes[$task]}
method=${methods[$task]}
seed=${SEED:-17}
export TRAIN_DATA_SIZE=${TRAIN_DATA_SIZE:-4} GROUP_SIZE=${GROUP_SIZE:-2}
export GEN_BATCH=${GEN_BATCH:-2} PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-4} VAL_DATA_SIZE=${VAL_DATA_SIZE:-2}
export WEBSHOP_PROFILE=${WEBSHOP_PROFILE:-small}
if (( dry_run )); then
    exec bash tools/long_baseline.sh "$environment" "$method" "$seed" --dry-run
fi

source "${GPU_VENV:-$bundle/.venv}/bin/activate"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export ALF_WORK="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "${ALF_WORK:-$bundle/work}")"
export ALFWORLD_DATA=${ALFWORLD_DATA:-"$ALF_WORK/alfworld"}
export HF_HOME=${HF_HOME:-"$bundle/cache/hf"} XDG_CACHE_HOME=${XDG_CACHE_HOME:-"$bundle/cache"}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export RAY_ADDRESS=local RAY_CPUS=${SLURM_CPUS_PER_TASK:?} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# vLLM's sleep allocator and expandable segments are incompatible.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export SAVE_FREQ=1 TRAIN_ADAPTER_ONLY=1 ALFWORLD_ARCHIVE_ADAPTERS=1
export PYTHONPATH="$bundle/research/verl-agent-study${PYTHONPATH:+:$PYTHONPATH}"
scratch_parent=${SLURM_TMPDIR:-/tmp}
if [[ ! -d "$scratch_parent" ]]; then scratch_parent=/tmp; fi
export TMPDIR
TMPDIR=$(mktemp -d "$scratch_parent/lm-smoke.XXXXXX")
export RAY_TMPDIR="$TMPDIR"

case_name="$environment-$MODEL_SIZE-$method"
mkdir -p "$ALF_WORK/smoke/${SLURM_ARRAY_JOB_ID:?}" "$ALF_WORK/schedules"
case_dir="$ALF_WORK/smoke/$SLURM_ARRAY_JOB_ID/$case_name"
mkdir "$case_dir"
export OUTPUT_DIR="$case_dir/train"
export TRAIN_METRICS_JSONL="$case_dir/train-metrics.jsonl"
model_path=${MODEL_PATH_1_5B:-}
if [[ "$MODEL_SIZE" == 7b ]]; then model_path=${MODEL_PATH_7B:-}; fi
unset MODEL_PATH
if [[ -n "$model_path" ]]; then export MODEL_PATH="$model_path"; fi
printf '{"case":"%s","environment":"%s","model":"%s","method":"%s","seed":%s,"job_id":"%s"}\n' \
    "$case_name" "$environment" "$MODEL_SIZE" "$method" "$seed" "$SLURM_JOB_ID" > "$case_dir/case.json"

stage=preflight
train_exit=""
eval_exit=""
gpu_monitor=""
stop_monitor() {
    if [[ -n "$gpu_monitor" ]]; then
        kill "$gpu_monitor" 2>/dev/null || true
        wait "$gpu_monitor" 2>/dev/null || true
        gpu_monitor=""
    fi
}
finish() {
    rc=$?
    trap - EXIT
    stop_monitor
    report_args=(summarize "$case_dir" --stage "$stage")
    if [[ -n "$train_exit" ]]; then report_args+=(--train-exit "$train_exit"); fi
    if [[ -n "$eval_exit" ]]; then report_args+=(--eval-exit "$eval_exit"); fi
    report_exit=0
    python3 tools/smoke_report.py "${report_args[@]}" || report_exit=$?
    if (( rc == 0 )); then rc=$report_exit; fi
    exit "$rc"
}
trap finish EXIT

gpu_ids=$(python3 tools/smoke_report.py gpu-ids)
nvidia-smi -i "$gpu_ids" --query-gpu=uuid,name,driver_version,memory.total --format=csv,noheader > "$case_dir/devices.csv"
stage=prepare_manifests
paths=$(python3 - "$environment" "$seed" "$TRAIN_DATA_SIZE" <<'PY'
import sys
sys.path.insert(0, "tools")
from experiment import evaluation_path, schedule_path
env, seed, width = sys.argv[1:]
print(schedule_path(env, int(seed), 2, int(width)))
print(evaluation_path(env, "dev" if env == "webshop" else "valid_seen"))
PY
)
schedule=${paths%%$'\n'*}
dev_manifest=${paths#*$'\n'}
(
    flock -x 9
    if [[ ! -s "$schedule" ]]; then
        python3 -u tools/long_schedule.py --env "$environment" "$seed" --updates 2 --games-per-update "$TRAIN_DATA_SIZE"
    fi
) 9>"$schedule.lock"
(
    flock -x 9
    if [[ ! -s "$dev_manifest" ]]; then python3 -u tools/long_eval.py prepare dev --env "$environment"; fi
) 9>"$dev_manifest.lock"
stage=train
nvidia-smi -i "$gpu_ids" --query-gpu=timestamp,uuid,name,memory.used,memory.total \
    --format=csv,noheader,nounits --loop-ms=1000 > "$case_dir/gpu-train.csv" &
gpu_monitor=$!
train_exit=0
bash tools/long_baseline.sh "$environment" "$method" "$seed" || train_exit=$?
stop_monitor
if (( train_exit != 0 )); then exit "$train_exit"; fi

stage=development_eval
eval_exit=0
python3 -u tools/long_eval.py run dev --env "$environment" --model-size "$MODEL_SIZE" \
    --adapter "$OUTPUT_DIR/adapters/global_step_2" --output "$case_dir/dev" \
    --limit "${SMOKE_EVAL_CASES:-2}" --batch 1 > "$case_dir/eval.log" 2>&1 || eval_exit=$?
cat "$case_dir/eval.log"
if (( eval_exit != 0 )); then exit "$eval_exit"; fi
stage=report
