#!/usr/bin/env bash
# One fresh, matched baseline on the GPUs allocated by the user's scheduler.
set -euo pipefail
if [[ $# != 2 || ! "$1" =~ ^(grpo|gigpo)$ || ! "$2" =~ ^[0-9]+$ ]]; then
    echo "Usage: bash tools/long_baseline.sh {grpo|gigpo} SEED" >&2
    exit 2
fi
bundle=$(cd "$(dirname "$0")/.." && pwd)
repo="$bundle/research/verl-agent-study"
work=${ALF_WORK:-"$bundle/work"}
steps=${UPDATES:-150}
method=$1
seed=$2
export ALFWORLD_DATA=${ALFWORLD_DATA:-"$work/alfworld"}
export MODEL_PATH="$bundle/assets/Qwen2.5-1.5B-Instruct"
export DATA_ROOT="$work/data/alfworld-pilot-16"
export TRAIN_DATA_SIZE=16 VAL_DATA_SIZE=4 GROUP_SIZE=8 MAX_RESPONSE_LENGTH=512 SKIP_DATA_PREPARE=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED="$seed" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
schedule="$work/schedules/seed-$seed-$steps.json"
test -s "$schedule" || { echo "Generate schedule first: python tools/long_schedule.py $seed --updates $steps" >&2; exit 2; }
test -s "$MODEL_PATH/model.safetensors"
test -s "$DATA_ROOT/text/train.parquet"
mkdir -p "$work/runs"
export OUTPUT_DIR="$work/runs/$method-seed$seed-steps$steps"
mkdir "$OUTPUT_DIR"
cp "$schedule" "$OUTPUT_DIR/schedule.json"
cd "$repo"
bash examples/gigpo_trainer/run_alfworld_smoke.sh hf \
    "algorithm.adv_estimator=$method" "env.seed=$seed" "actor_rollout_ref.model.init_seed=$seed" \
    env.max_steps=50 "env.alfworld.trace_dir=$OUTPUT_DIR/traces" \
    "+env.alfworld.training_manifest=$OUTPUT_DIR/schedule.json" +env.alfworld.first_iteration=1 \
    env.alfworld.sort_train_games=True data.shuffle=False \
    "actor_rollout_ref.rollout.micro_batch_size=${GEN_BATCH:-4}" \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    "trainer.n_gpus_per_node=${GPUS:-1}" "ray_init.num_cpus=${RAY_CPUS:-24}" \
    "trainer.total_epochs=$steps" "trainer.total_training_steps=$steps" \
    "trainer.save_freq=${SAVE_FREQ:-25}" trainer.test_freq=-1 trainer.val_before_train=False \
    "trainer.experiment_name=$method-seed$seed" trainer.project_name=alfworld_long
