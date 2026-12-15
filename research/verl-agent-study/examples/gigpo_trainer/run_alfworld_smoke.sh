#!/usr/bin/env bash
set -euo pipefail
set -x

ENGINE=${1:-hf}
if (( $# > 0 )); then
    shift
fi

if [[ "$ENGINE" == vllm && "${GPUS:-1}" == 1 ]]; then
    export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
fi

# Small, single-GPU LoRA settings for checking ALFWorld rollout and one
# GiGPO update with Qwen2.5-1.5B. The HF backend is tested on a 32GB RTX 5090;
# the observed memory peak exceeds 24GB. This checks the training pipeline.
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}
DATA_ROOT=${DATA_ROOT:-"$HOME/data/verl-agent"}
train_data_size=${TRAIN_DATA_SIZE:-2}
val_data_size=${VAL_DATA_SIZE:-4}
group_size=${GROUP_SIZE:-2}
mode="mean_std_norm"
RUN_ID=$(date +%Y%m%d-%H%M%S)
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/runs/alfworld-gigpo-smoke-$RUN_ID"}
mkdir -p "$OUTPUT_DIR/rollouts" "$OUTPUT_DIR/checkpoints"

if [[ "${SKIP_DATA_PREPARE:-0}" != "1" ]]; then
    python3 -m examples.data_preprocess.prepare \
        --mode 'text' \
        --local_dir "$DATA_ROOT" \
        --train_data_size "$train_data_size" \
        --val_data_size "$val_data_size"
fi
test -s "$DATA_ROOT/text/train.parquet"
test -s "$DATA_ROOT/text/test.parquet"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    data.train_files="$DATA_ROOT/text/train.parquet" \
    data.val_files="$DATA_ROOT/text/test.parquet" \
    data.train_batch_size="$train_data_size" \
    data.val_batch_size="$val_data_size" \
    data.max_prompt_length=2048 \
    data.max_response_length="${MAX_RESPONSE_LENGTH:-128}" \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.lora_rank=16 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    "actor_rollout_ref.actor.fsdp_config.param_offload=${ALF_PARAM_OFFLOAD:-False}" \
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ALF_OPTIMIZER_OFFLOAD:-False}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name="$ENGINE" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.25 \
    actor_rollout_ref.rollout.max_num_seqs=8 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode="$mode" \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=8 \
    env.rollout.n="$group_size" \
    "env.resources_per_worker.num_cpus=${ALF_WORKER_CPUS:-0.1}" \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name=verl_agent_alfworld_smoke \
    trainer.experiment_name="gigpo_qwen2.5_1.5b_lora_smoke_$RUN_ID" \
    trainer.default_local_dir="$OUTPUT_DIR/checkpoints" \
    trainer.rollout_data_dir="$OUTPUT_DIR/rollouts" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=1 \
    trainer.test_freq=1 \
    trainer.total_epochs=1 \
    trainer.val_before_train=True \
    trainer.resume_mode=disable \
    "$@" 2>&1 | tee "${TRAIN_LOG:-$OUTPUT_DIR/train.log}"
