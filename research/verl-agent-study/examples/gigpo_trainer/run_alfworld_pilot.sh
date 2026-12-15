#!/usr/bin/env bash
set -euo pipefail

# A short learning experiment: 16 task slots / batch 2 = 8 rollout-and-train
# iterations per epoch. Each task has two sampled trajectories. ALFWorld games
# come from the environment; the parquet rows only determine the batch count.
export TRAIN_DATA_SIZE=${TRAIN_DATA_SIZE:-16}
export VAL_DATA_SIZE=${VAL_DATA_SIZE:-16}
export GROUP_SIZE=${GROUP_SIZE:-2}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-256}
PILOT_EPOCHS=${PILOT_EPOCHS:-1}
PILOT_BATCH_TASKS=${PILOT_BATCH_TASKS:-2}
for name in TRAIN_DATA_SIZE VAL_DATA_SIZE GROUP_SIZE MAX_RESPONSE_LENGTH PILOT_EPOCHS PILOT_BATCH_TASKS; do
    if [[ ! "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$name must be a positive integer" >&2
        exit 1
    fi
done
train_rows=$TRAIN_DATA_SIZE
if [[ "${SKIP_DATA_PREPARE:-0}" == "1" ]]; then
    pilot_data_root=${DATA_ROOT:-"$HOME/data/verl-agent"}
    if [[ ! -s "$pilot_data_root/text/train.parquet" ]]; then
        echo "Cached training data is missing: $pilot_data_root/text/train.parquet" >&2
        exit 1
    fi
    train_rows=$(python3 -c 'import pyarrow.parquet as pq, sys; print(pq.read_metadata(sys.argv[1]).num_rows)' "$pilot_data_root/text/train.parquet")
fi
steps_per_epoch=$(( train_rows / PILOT_BATCH_TASKS ))
if (( steps_per_epoch < 1 )); then
    echo 'The training data has fewer rows than PILOT_BATCH_TASKS.' >&2
    exit 1
fi
available_steps=$(( steps_per_epoch * PILOT_EPOCHS ))
PILOT_STEPS=${PILOT_STEPS:-$available_steps}
if [[ ! "$PILOT_STEPS" =~ ^[1-9][0-9]*$ ]] || (( PILOT_STEPS > available_steps )); then
    echo "PILOT_STEPS must be between 1 and $available_steps; increase PILOT_EPOCHS for more training batches." >&2
    exit 1
fi
if [[ "${PILOT_DRY_RUN:-0}" == "1" ]]; then
    printf '{"train_rows":%s,"tasks_per_batch":%s,"trajectories_per_batch":%s,"steps_per_epoch":%s,"epochs":%s,"training_steps":%s}\n' \
        "$train_rows" "$PILOT_BATCH_TASKS" "$(( PILOT_BATCH_TASKS * GROUP_SIZE ))" "$steps_per_epoch" "$PILOT_EPOCHS" "$PILOT_STEPS"
    exit 0
fi

bash examples/gigpo_trainer/run_alfworld_smoke.sh hf \
    data.train_batch_size="$PILOT_BATCH_TASKS" \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    env.max_steps=30 \
    +env.alfworld.fixed_eval_tasks=True \
    +env.log_rollout_progress=True \
    trainer.total_epochs="$PILOT_EPOCHS" \
    trainer.total_training_steps="$PILOT_STEPS" \
    trainer.save_freq=2 \
    trainer.test_freq=8 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.project_name=verl_agent_alfworld_pilot \
    trainer.experiment_name=gigpo_qwen2.5_1.5b_lora_pilot \
    ray_init.num_cpus=12 \
    ++data.dataloader_num_workers=0 \
    "$@"
