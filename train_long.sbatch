#!/usr/bin/env bash
#SBATCH -J llm-long
#SBATCH -p gpu_4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH -c 12
#SBATCH --time=03:00:00
#SBATCH --array=0-3,6-7%1
#SBATCH -o logs/%x-%A_%a.log
set -euo pipefail
umask 077

if [[ "${1:-}" == --dry-run ]]; then
    dry_run=1
    bundle=$(cd "$(dirname "$0")" && pwd)
    task=${2:-0}
else
    dry_run=0
    bundle=${SLURM_SUBMIT_DIR:?Submit from the repository root}
    task=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
fi
cd "$bundle"
phase=${LONG_PHASE:-calibrate}
label=${LONG_RUN:-}
if (( dry_run )) && [[ -z "$label" ]]; then label=preview; fi
if [[ ! "$task" =~ ^[0-7]$ || ! "$phase" =~ ^(calibrate|train|eval)$ || ! "$label" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo "Use array index 0–7, LONG_PHASE=calibrate/train/eval and a LONG_RUN label." >&2
    exit 2
fi
if [[ "${GPUS:-2}" != 2 ]]; then
    echo "train_long.sbatch uses two GPUs per job." >&2
    exit 2
fi

envs=(webshop webshop webshop webshop alfworld alfworld alfworld alfworld)
sizes=(1.5b 1.5b 7b 7b 7b 7b 1.5b 1.5b)
methods=(grpo gigpo grpo gigpo grpo gigpo grpo gigpo)
segments=(12 12 6 6 2 2 2 2)
environment=${envs[$task]}
method=${methods[$task]}
seed=${SEED:-17}
per_job=${UPDATES_PER_JOB:-${segments[$task]}}
export MODEL_SIZE=${sizes[$task]} GPUS=2
export UPDATES=${UPDATES:-150} CALIBRATION_UPDATES=${CALIBRATION_UPDATES:-5}
if [[ ! "$UPDATES" =~ ^[1-9][0-9]*$ || ! "$CALIBRATION_UPDATES" =~ ^[1-9][0-9]*$ ]] ||
    (( CALIBRATION_UPDATES > UPDATES )); then
    echo "Use positive update counts with CALIBRATION_UPDATES at or below UPDATES." >&2
    exit 2
fi
export TRAIN_DATA_SIZE=${TRAIN_DATA_SIZE:-4} GROUP_SIZE=${GROUP_SIZE:-2} VAL_DATA_SIZE=${VAL_DATA_SIZE:-2}
export GEN_BATCH=${GEN_BATCH:-2} PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-4}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.45}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-512} WEBSHOP_PROFILE=${WEBSHOP_PROFILE:-small}
if [[ "$environment" == webshop ]]; then
    export MAX_ENV_STEPS=${MAX_ENV_STEPS:-15} MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
else
    export MAX_ENV_STEPS=${MAX_ENV_STEPS:-50} MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
fi
export SAVE_FREQ=5 TRAIN_ADAPTER_ONLY=0 ALFWORLD_ARCHIVE_ADAPTERS=1 LONG_EVAL_CASES=${LONG_EVAL_CASES:-20}
eval_points_per_job=${LONG_EVAL_POINTS_PER_JOB:-2}
if [[ ! "$eval_points_per_job" =~ ^[1-9][0-9]*$ ]]; then
    echo "LONG_EVAL_POINTS_PER_JOB must be a positive checkpoint count." >&2
    exit 2
fi
if [[ ! "$seed" =~ ^(0|[1-9][0-9]*)$ || ! "$per_job" =~ ^[1-9][0-9]{0,2}$ || ! "$LONG_EVAL_CASES" =~ ^[1-9][0-9]*$ ]]; then
    echo "Use a numeric seed and positive UPDATES_PER_JOB and LONG_EVAL_CASES." >&2
    exit 2
fi

export ALF_WORK="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "${ALF_WORK:-$bundle/work}")"
case_dir="$ALF_WORK/long/$label/$environment-$MODEL_SIZE-$method"
export OUTPUT_DIR="$case_dir/train"
phase_target=$UPDATES
if [[ "$phase" == calibrate ]]; then phase_target=$CALIBRATION_UPDATES; fi
if (( dry_run )); then
    printf 'phase=%s run=%s calibration=%s total=%s updates_per_job=%s eval_cases=%s full_checkpoints_retained=2\n' \
        "$phase" "$label" "$CALIBRATION_UPDATES" "$UPDATES" "$per_job" "$LONG_EVAL_CASES"
    if [[ "$phase" == eval ]]; then
        printf 'environment=%s model=%s method=%s seed=%s points_per_job=%s output=%s\n' \
            "$environment" "$MODEL_SIZE" "$method" "$seed" "$eval_points_per_job" "$case_dir"
        python3 tools/learning_curve.py milestones "$UPDATES"
        exit 0
    fi
    if (( per_job > phase_target )); then per_job=$phase_target; fi
    RESUME_FROM_STEP=0 STOP_AT_UPDATE=$per_job bash tools/long_baseline.sh "$environment" "$method" "$seed" --dry-run
    exit 0
fi

source "${GPU_VENV:-$bundle/.venv}/bin/activate"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export ALFWORLD_DATA=${ALFWORLD_DATA:-"$ALF_WORK/alfworld"}
export HF_HOME=${HF_HOME:-"$bundle/cache/hf"} XDG_CACHE_HOME=${XDG_CACHE_HOME:-"$bundle/cache"}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export RAY_ADDRESS=local RAY_CPUS=${SLURM_CPUS_PER_TASK:?} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Preserve the allocator setting used by the successful dual-GPU runs.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export PYTHONPATH="$bundle/research/verl-agent-study${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$case_dir/jobs" "$ALF_WORK/schedules"
exec 9>"$case_dir/.lock"
flock -n 9 || { echo "An active job already holds $case_dir." >&2; exit 2; }
attempt=$(mktemp -d "$case_dir/jobs/${SLURM_JOB_ID:?}.XXXXXX")
git rev-parse HEAD > "$attempt/commit.txt"
gpu_ids=$(python3 tools/smoke_report.py gpu-ids)
nvidia-smi -i "$gpu_ids" --query-gpu=uuid,name,driver_version,memory.total --format=csv,noheader > "$attempt/devices.csv"

model_path=${MODEL_PATH_1_5B:-}
if [[ "$MODEL_SIZE" == 7b ]]; then model_path=${MODEL_PATH_7B:-}; fi
model_args=(--model-size "$MODEL_SIZE")
if [[ -n "$model_path" ]]; then model_args+=(--model-path "$model_path"); fi
MODEL_PATH=$(python3 tools/experiment.py "${model_args[@]}")
export MODEL_PATH

paths=$(python3 - "$environment" "$seed" "$UPDATES" "$TRAIN_DATA_SIZE" <<'PY'
import sys

sys.path.insert(0, "tools")
from experiment import evaluation_path, schedule_path

environment, seed, updates, width = sys.argv[1:]
print(schedule_path(environment, int(seed), int(updates), int(width)))
print(evaluation_path(environment, "dev" if environment == "webshop" else "valid_seen"))
PY
)
schedule=${paths%%$'\n'*}
dev_manifest=${paths#*$'\n'}
(
    flock -x 8
    if [[ ! -s "$schedule" ]]; then
        python3 -u tools/long_schedule.py --env "$environment" "$seed" --updates "$UPDATES" --games-per-update "$TRAIN_DATA_SIZE"
    fi
) 8>"$schedule.lock"
(
    flock -x 8
    if [[ ! -s "$dev_manifest" ]]; then python3 -u tools/long_eval.py prepare dev --env "$environment"; fi
) 8>"$dev_manifest.lock"

start=$(python3 tools/long_run.py prepare "$case_dir" "$attempt" "$environment" "$MODEL_SIZE" "$method" "$seed" "$phase")
if [[ "$phase" == eval ]]; then
    python3 -u tools/learning_curve.py evaluate "$case_dir" --max-points "$eval_points_per_job" \
        2>&1 | tee "$attempt/eval.log"
    exit 0
fi
if (( start >= phase_target )); then
    printf '%s is already at update %s (phase target %s).\n' "$case_dir" "$start" "$phase_target"
    exit 0
fi
end=$(( start + per_job ))
if (( end > phase_target )); then end=$phase_target; fi
export RESUME_FROM_STEP=$start STOP_AT_UPDATE=$end TRAIN_LOG="$attempt/train.log" TRAIN_METRICS_JSONL="$attempt/train-metrics.jsonl"

scratch_parent=${SLURM_TMPDIR:-/tmp}
if [[ ! -d "$scratch_parent" ]]; then scratch_parent=/tmp; fi
scratch=$(mktemp -d "$scratch_parent/lm-long.XXXXXX")
export TMPDIR="$scratch" RAY_TMPDIR="$scratch"
gpu_monitor=""
stop_monitor() {
    if [[ -n "$gpu_monitor" ]]; then
        kill "$gpu_monitor" 2>/dev/null || true
        wait "$gpu_monitor" 2>/dev/null || true
        gpu_monitor=""
    fi
}
cleanup() {
    stop_monitor
    rm -rf -- "$scratch"
}
trap cleanup EXIT

printf 'Training updates %s–%s of %s. Evidence in %s\n' "$(( start + 1 ))" "$end" "$UPDATES" "$attempt"
nvidia-smi -i "$gpu_ids" --query-gpu=timestamp,uuid,name,memory.used,memory.total \
    --format=csv,noheader,nounits --loop-ms=1000 > "$attempt/gpu-train.csv" &
gpu_monitor=$!
train_exit=0
bash tools/long_baseline.sh "$environment" "$method" "$seed" || train_exit=$?
stop_monitor
python3 tools/long_run.py summarize "$case_dir" "$attempt" "$start" "$end" "$train_exit"
