#!/usr/bin/env bash
set -euo pipefail

# Run real PPO forward/backward with a zero learning rate. Greedy rollouts keep
# the same task trajectories across microbatch candidates. This is a short
# calibration, not a learning experiment or a guarantee for longer prompts.
export MODEL_PATH=${MODEL_PATH:-./work/models/Qwen2.5-1.5B-Instruct}
export DATA_ROOT=${DATA_ROOT:-./work/data/alfworld-pilot-16}
export SKIP_DATA_PREPARE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
BENCH_ROOT=${BENCH_ROOT:-"$PWD/runs/gpu-calibration-$(date +%Y%m%d-%H%M%S)"}
BENCH_SECONDS=${BENCH_SECONDS:-600}
MICRO_BATCHES=${MICRO_BATCHES:-"1 2"}
if [[ ! "$BENCH_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo 'BENCH_SECONDS must be a positive integer.' >&2
    exit 1
fi
mkdir -p "$BENCH_ROOT"
MONITOR_PID=""
cleanup_monitor() {
    if [[ -n "$MONITOR_PID" ]]; then
        kill "$MONITOR_PID" 2>/dev/null || true
        wait "$MONITOR_PID" 2>/dev/null || true
        MONITOR_PID=""
    fi
}
trap cleanup_monitor EXIT
test -d "$MODEL_PATH"
test -s "$DATA_ROOT/text/train.parquet"
python3 -c 'import torch; assert torch.cuda.is_available(), "A CUDA GPU is required"'
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; then
    echo 'The GPU already has a compute process; run calibration on an idle GPU.' >&2
    exit 1
fi
TASK_STARTED=$(date +%s)
for micro in $MICRO_BATCHES; do
    if [[ ! "$micro" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid MICRO_BATCHES value: $micro" >&2
        exit 1
    fi
    remaining=$(( BENCH_SECONDS - $(date +%s) + TASK_STARTED ))
    if (( remaining < 60 )); then
        break
    fi
    export OUTPUT_DIR="$BENCH_ROOT/micro-$micro"
    mkdir -p "$OUTPUT_DIR"
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw \
        --format=csv,nounits --loop-ms=500 > "$OUTPUT_DIR/gpu-monitor.csv" 2>&1 &
    MONITOR_PID=$!
    if timeout --signal=TERM --kill-after=15s "$remaining" \
        bash examples/gigpo_trainer/run_alfworld_pilot.sh \
        trainer.total_training_steps=1 \
        actor_rollout_ref.actor.optim.lr=0 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$micro" \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$micro" \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$micro" \
        actor_rollout_ref.rollout.do_sample=False \
        env.max_steps=8 \
        trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 \
        > "$OUTPUT_DIR/launcher.log" 2>&1; then
        printf '0\n' > "$OUTPUT_DIR/exit_code.txt"
    else
        code=$?
        printf '%s\n' "$code" > "$OUTPUT_DIR/exit_code.txt"
    fi
    cleanup_monitor
done
python3 -m examples.gigpo_trainer.summarize_gpu_calibration "$BENCH_ROOT"
