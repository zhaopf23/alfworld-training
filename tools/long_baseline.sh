#!/usr/bin/env bash
# GRPO/GiGPO baseline in the active GPU environment.
set -euo pipefail
legacy=0
case "${1:-}" in
    grpo|gigpo) environment=alfworld; legacy=1 ;;
    alfworld|webshop) environment=$1; shift ;;
    *) echo "Usage: bash tools/long_baseline.sh [alfworld|webshop] {grpo|gigpo} SEED [--dry-run]" >&2; exit 2 ;;
esac
if [[ $# -lt 2 || $# -gt 3 || ! "$1" =~ ^(grpo|gigpo)$ || ! "$2" =~ ^[0-9]+$ || ( $# == 3 && "$3" != --dry-run ) ]]; then
    echo "Provide a method, a numeric seed and optionally --dry-run." >&2
    exit 2
fi
method=$1
seed=$2
dry_run=$(( $# == 3 ))
bundle=$(cd "$(dirname "$0")/.." && pwd)
repo="$bundle/research/verl-agent-study"
export ALF_WORK="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "${ALF_WORK:-$bundle/work}")"
steps=${UPDATES:-$(( legacy ? 150 : 2 ))}
size=${MODEL_SIZE:-1.5b}
gpus=${GPUS:-1}
train=${TRAIN_DATA_SIZE:-16}
group=${GROUP_SIZE:-8}
val=${VAL_DATA_SIZE:-4}
gen_batch=${GEN_BATCH:-4}
mini=${PPO_MINI_BATCH_SIZE:-16}
save=${SAVE_FREQ:-25}
cpus=${RAY_CPUS:-24}
stop_at=${STOP_AT_UPDATE:-}
resume_step=${RESUME_FROM_STEP:-0}
if [[ ! "$resume_step" =~ ^(0|[1-9][0-9]*)$ || ( -n "$stop_at" && ! "$stop_at" =~ ^[1-9][0-9]*$ ) ]]; then
    echo "STOP_AT_UPDATE and RESUME_FROM_STEP must be numeric update counts." >&2
    exit 2
fi
if [[ ! "$size" =~ ^(1\.5b|7b)$ ]]; then echo "MODEL_SIZE must be 1.5b or 7b." >&2; exit 2; fi
for value in "$steps" "$gpus" "$train" "$group" "$val" "$gen_batch" "$mini" "$save" "$cpus"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then echo "Counts must be positive base-10 integers." >&2; exit 2; fi
done
if [[ -n "$stop_at" ]] && (( stop_at > steps || stop_at <= resume_step )); then
    echo "STOP_AT_UPDATE must follow RESUME_FROM_STEP and stay within UPDATES=$steps." >&2
    exit 2
fi
if (( resume_step > 0 )) && [[ -z "$stop_at" || "${TRAIN_ADAPTER_ONLY:-0}" == 1 ]]; then
    echo "Continuing a segment requires STOP_AT_UPDATE and full checkpoints." >&2
    exit 2
fi
if (( gpus > 2 || group < 2 || mini > train * group )); then
    echo "Use at most two GPUs, at least two trajectories per task and a mini-batch within the rollout batch." >&2
    exit 2
fi
for variable in train group val gen_batch mini; do
    if (( ${!variable} % gpus )); then
        echo "$variable=${!variable} must be divisible by GPUS=$gpus" >&2
        exit 2
    fi
done
if [[ "$size" == 7b && "$gpus" != 2 ]]; then
    echo "The 7B preset requires two GPUs on one node." >&2
    exit 2
fi
if (( gpus == 2 )); then
    engine=vllm
    tp=2
    param_offload=True
    optimizer_offload=True
    memory=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.45}
else
    engine=hf
    tp=1
    param_offload=${ALF_PARAM_OFFLOAD:-False}
    optimizer_offload=${ALF_OPTIMIZER_OFFLOAD:-False}
    memory=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.25}
fi
profile=${WEBSHOP_PROFILE:-small}
if [[ "$environment" == webshop && ! "$profile" =~ ^(small|full)$ ]]; then
    echo "WEBSHOP_PROFILE must be small or full." >&2
    exit 2
fi
prefix=""
env_name=alfworld/AlfredTWEnv
max_steps=50
max_prompt=2048
if [[ "$environment" == webshop ]]; then
    prefix="webshop-$profile-"
    env_name=Webshop
    max_steps=15
    max_prompt=4096
fi
max_steps=${MAX_ENV_STEPS:-$max_steps}
max_prompt=${MAX_PROMPT_LENGTH:-$max_prompt}
max_response=${MAX_RESPONSE_LENGTH:-512}
for value in "$max_steps" "$max_prompt" "$max_response"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then echo "Step and token limits must be positive integers." >&2; exit 2; fi
done
suffix=""
if (( train != 16 )); then suffix="-games$train"; fi
schedule="$ALF_WORK/schedules/${prefix}seed-$seed-$steps$suffix.json"
default_run="$ALF_WORK/runs/$environment-$size-$method-seed$seed-steps$steps"
if (( legacy )) && [[ "$size" == 1.5b ]]; then
    default_run="$ALF_WORK/runs/$method-seed$seed-steps$steps"
fi
requested_model=${MODEL_PATH:-}
if (( dry_run )); then
    printf 'environment=%s model=%s method=%s seed=%s updates=%s gpus=%s engine=%s tp=%s\n' \
        "$environment" "$size" "$method" "$seed" "$steps" "$gpus" "$engine" "$tp"
    printf 'train=%s group=%s val=%s gen_batch=%s ppo_mini_batch_size=%s ppo_micro_batch_size_per_gpu=1\n' \
        "$train" "$group" "$val" "$gen_batch" "$mini"
    printf 'param_offload=%s optimizer_offload=%s use_remove_padding=True enable_gradient_checkpointing=True gpu_memory_utilization=%s\n' \
        "$param_offload" "$optimizer_offload" "$memory"
    printf 'max_steps=%s prompt_tokens=%s response_tokens=%s schedule=%s output=%s\n' \
        "$max_steps" "$max_prompt" "$max_response" "$schedule" "${OUTPUT_DIR:-$default_run}"
    if [[ -n "$stop_at" ]]; then
        printf 'resume_from=%s stop_at=%s checkpoint_every=%s\n' "$resume_step" "$stop_at" "$save"
    fi
    exit 0
fi
test -s "$schedule" || { echo "Missing schedule: $schedule" >&2; exit 2; }
python3 - "$schedule" "$environment" "$seed" "$steps" "$train" <<'PY'
import json
import sys
from pathlib import Path
path, environment, seed, updates, width = sys.argv[1:]
data = json.loads(Path(path).read_text())
rounds = data["training_schedule"]
if (
    data.get("environment", "alfworld") != environment
    or data["seed"] != int(seed)
    or len(rounds) != int(updates)
    or any(row["iteration"] != i or len(row["games"]) != int(width) for i, row in enumerate(rounds, 1))
):
    raise SystemExit(f"Schedule does not match launch arguments: {path}")
PY
model_args=(--model-size "$size")
if (( gpus == 2 )); then model_args+=(--require-dual-gpu); fi
if [[ -n "$requested_model" ]]; then model_args+=(--model-path "$requested_model"); fi
export MODEL_PATH
MODEL_PATH=$(python3 "$bundle/tools/experiment.py" "${model_args[@]}")
export ALFWORLD_DATA=${ALFWORLD_DATA:-"$ALF_WORK/alfworld"}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED="$seed" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export TRAIN_DATA_SIZE="$train" VAL_DATA_SIZE="$val" GROUP_SIZE="$group" MAX_RESPONSE_LENGTH="$max_response"
export ALF_PARAM_OFFLOAD="$param_offload" ALF_OPTIMIZER_OFFLOAD="$optimizer_offload"
export ALFWORLD_ARCHIVE_ADAPTERS=${ALFWORLD_ARCHIVE_ADAPTERS:-1}
export OUTPUT_DIR=${OUTPUT_DIR:-"$default_run"}
OUTPUT_DIR="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$OUTPUT_DIR")"
if (( resume_step > 0 )); then
    checkpoint="$OUTPUT_DIR/checkpoints/global_step_$resume_step"
    if [[ ! -s "$checkpoint/data.pt" ]] || ! cmp -s "$schedule" "$OUTPUT_DIR/schedule.json"; then
        echo "Resume requires the checkpoint and the original training schedule in $OUTPUT_DIR." >&2
        exit 2
    fi
else
    mkdir -p "$(dirname "$OUTPUT_DIR")"
    mkdir "$OUTPUT_DIR"
    cp "$schedule" "$OUTPUT_DIR/schedule.json"
fi

export DATA_ROOT=${DATA_ROOT:-"$ALF_WORK/data/alfworld-pilot-16"}
export SKIP_DATA_PREPARE=1
if [[ "$environment" == webshop || "${ALF_PREPARE_TEXT_BATCH:-0}" == 1 ]] || (( train != 16 )); then
    export DATA_ROOT="$OUTPUT_DIR/data"
    if (( resume_step == 0 )); then
        python3 "$bundle/tools/prepare_text_batch.py" "$DATA_ROOT/text" "$train" "$val"
    fi
fi
overrides=(
    "algorithm.adv_estimator=$method" "env.env_name=$env_name" "env.seed=$seed"
    "actor_rollout_ref.model.init_seed=$seed" "+actor_rollout_ref.rollout.seed=$seed"
    "env.max_steps=$max_steps" "data.max_prompt_length=$max_prompt" data.shuffle=False
    "actor_rollout_ref.rollout.micro_batch_size=$gen_batch"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$tp"
    "actor_rollout_ref.rollout.gpu_memory_utilization=$memory"
    "actor_rollout_ref.actor.ppo_mini_batch_size=$mini"
    "trainer.n_gpus_per_node=$gpus" "ray_init.num_cpus=$cpus"
    "trainer.total_epochs=$steps" "trainer.total_training_steps=$steps"
    "trainer.save_freq=$save" trainer.test_freq=-1 trainer.val_before_train=False
    "trainer.experiment_name=$method-seed$seed" "trainer.project_name=${environment}_long"
)
if [[ "$environment" == alfworld ]]; then
    overrides+=(
        "env.alfworld.trace_dir=${ALFWORLD_TRACE_DIR:-$OUTPUT_DIR/traces}" "+env.alfworld.training_manifest=$OUTPUT_DIR/schedule.json"
        "+env.alfworld.first_iteration=$(( resume_step + 1 ))" env.alfworld.sort_train_games=True
    )
else
    overrides+=(data.truncation=left "env.webshop.training_manifest=$OUTPUT_DIR/schedule.json" "env.webshop.profile=$profile")
    if (( resume_step > 0 )); then
        overrides+=("env.webshop.first_iteration=$(( resume_step + 1 ))")
    fi
fi
if [[ -n "${ALF_COMPILE_ENTROPY:-}" ]]; then
    overrides+=("actor_rollout_ref.actor.use_torch_compile=$ALF_COMPILE_ENTROPY")
fi
if [[ -n "$stop_at" ]]; then
    overrides+=("trainer.stop_at_update=$stop_at" trainer.keep_full_checkpoints=2)
fi
if (( resume_step > 0 )); then
    overrides+=(trainer.resume_mode=resume_path "trainer.resume_from_path=$checkpoint")
fi
if [[ "$engine" == vllm ]]; then
    overrides+=(
        "actor_rollout_ref.rollout.max_num_seqs=$gen_batch"
        +actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
        actor_rollout_ref.rollout.load_format=safetensors
        actor_rollout_ref.rollout.layered_summon=True
        actor_rollout_ref.rollout.free_cache_engine=True
    )
fi
export TRAIN_ADAPTER_ONLY=${TRAIN_ADAPTER_ONLY:-0}
cd "$repo"
bash examples/gigpo_trainer/run_alfworld_smoke.sh "$engine" "${overrides[@]}"
