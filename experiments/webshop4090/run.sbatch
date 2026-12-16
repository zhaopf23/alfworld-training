#!/usr/bin/env bash
#SBATCH -J ws-full150
#SBATCH -p gpu_4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --output=ws-full150-%j.log
#SBATCH --mail-type=FAIL,END
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${WS_SOURCE:?set WS_SOURCE}" "${MODEL_PATH_1_5B:?set MODEL_PATH_1_5B}"
export WS_METHOD=${WS_METHOD:-grpo}
export WS_OUTPUT=${WS_OUTPUT:-$PWD/work/webshop4090/full-$WS_METHOD}
script=experiments/webshop4090/run.sbatch
if [[ ${WS_NEXT_GIGPO:-0} = 1 && $WS_METHOD != grpo ]]; then
    echo "WS_NEXT_GIGPO requires WS_METHOD=grpo" >&2
    exit 2
fi
trap 'touch "$WS_OUTPUT/handoff"' USR1
python -u experiments/webshop4090/long.py "$WS_SOURCE" "$MODEL_PATH_1_5B" "$WS_OUTPUT" --method "$WS_METHOD" "$@" &
child=$!
while true; do
    result=0
    wait "$child" || result=$?
    if ! kill -0 "$child" 2>/dev/null; then break; fi
done
if [[ $result = 75 && -n ${SLURM_JOB_ID:-} ]]; then
    sbatch --dependency="afterok:$SLURM_JOB_ID" --export=ALL "$script"
    exit 0
fi
if [[ $result = 0 && $# = 0 && ${WS_NEXT_GIGPO:-0} = 1 ]]; then
    export WS_METHOD=gigpo WS_NEXT_GIGPO=0 WS_OUTPUT="$WS_OUTPUT-gigpo"
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        sbatch --dependency="afterok:$SLURM_JOB_ID" --export=ALL "$script"
    else
        exec bash "$script"
    fi
fi
exit "$result"
