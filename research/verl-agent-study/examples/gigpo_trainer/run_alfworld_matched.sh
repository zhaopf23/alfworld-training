#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export TRAIN_DATA_SIZE=16 VAL_DATA_SIZE=16 PILOT_BATCH_TASKS=2 GROUP_SIZE=4
export PILOT_EPOCHS=1 PILOT_STEPS=${PILOT_STEPS:-4}
export MAX_RESPONSE_LENGTH=256
if [[ "${PAIR_DRY_RUN:-0}" == "1" ]]; then
    SKIP_DATA_PREPARE=0 PILOT_DRY_RUN=1 bash examples/gigpo_trainer/run_alfworld_pilot.sh
    exit 0
fi

export MODEL_PATH=${MODEL_PATH:-./work/models/Qwen2.5-1.5B-Instruct}
export DATA_ROOT=${DATA_ROOT:-./work/data/alfworld-pilot-16}
export SKIP_DATA_PREPARE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
: "${ALFWORLD_DATA:?Activate the AutoDL environment and set ALFWORLD_DATA first}"
test -s "$MODEL_PATH/config.json"
test -d "$ALFWORLD_DATA/json_2.1.1/train"
test -d "$ALFWORLD_DATA/json_2.1.1/valid_seen"
python3 -m examples.gigpo_trainer.prepare_alfworld_pilot_data --data-root "$DATA_ROOT"
python3 - <<'PY'
import torch

if not torch.cuda.is_available():
    raise RuntimeError("The matched training runs require CUDA")
PY
PILOT_DRY_RUN=1 bash examples/gigpo_trainer/run_alfworld_pilot.sh

pair_seconds=${PAIR_SECONDS:-6600}
generation_batch_size=${GENERATION_BATCH_SIZE:-8}
for value in "$pair_seconds" "$generation_batch_size"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo 'PAIR_SECONDS and GENERATION_BATCH_SIZE must be positive integers' >&2
        exit 1
    fi
done
pair_root=${PAIR_ROOT:-"$PWD/runs/alfworld-matched-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$(dirname "$pair_root")"
mkdir "$pair_root"
pair_root=$(cd "$pair_root" && pwd)
echo "Paired run artifacts: $pair_root"
printf 'git_head=%s\nmodel=%s\ndata=%s\nsteps=%s\nseconds=%s\ngeneration_batch_size=%s\nactor_init_seed=0\n' \
    "$(git rev-parse HEAD 2>/dev/null || cat SOURCE_COMMIT 2>/dev/null || printf 'unknown')" \
    "$MODEL_PATH" "$ALFWORLD_DATA" "$PILOT_STEPS" "$pair_seconds" "$generation_batch_size" \
    > "$pair_root/settings.txt"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw \
    --format=csv,nounits --loop-ms=500 > "$pair_root/gpu-monitor.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT

start=$SECONDS
for method in grpo gigpo; do
    remaining=$((pair_seconds - (SECONDS - start)))
    if (( remaining <= 0 )); then
        echo "Training time budget reached before $method" >&2
        exit 1
    fi
    OUTPUT_DIR="$pair_root/$method" timeout --signal=TERM --kill-after=30 "$remaining" \
        bash examples/gigpo_trainer/run_alfworld_pilot.sh \
        algorithm.adv_estimator="$method" \
        trainer.experiment_name="alfworld_paired_$method" \
        trainer.test_freq="$PILOT_STEPS" \
        env.alfworld.trace_dir="$pair_root/$method/traces" \
        env.alfworld.sort_train_games=True \
        actor_rollout_ref.model.init_seed=0 \
        actor_rollout_ref.rollout.micro_batch_size="$generation_batch_size"
done

python3 -m examples.gigpo_trainer.alfworld_pair_report "$pair_root" --steps "$PILOT_STEPS" \
    > "$pair_root/report.json.tmp"
mv "$pair_root/report.json.tmp" "$pair_root/report.json"
echo "Paired comparison verified: $pair_root/report.json"
