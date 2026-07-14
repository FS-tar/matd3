#!/usr/bin/env bash
set -euo pipefail

# Run MAPPO_aaai first, then train the three MAPPO_aaai constraint variants
# from the latest MAPPO_aaai checkpoint.
#
# Usage:
#   bash scripts/train_mappo_aaai_constraints.sh
#
# Optional environment variables:
#   BASE_COMMON_ARGS     Args for MAPPO_aaai. Defaults to obstacle_num=0.
#   CBF_COMMON_ARGS      Args for MAPPO_aaai_cbf. Defaults to obstacle_num=3.
#   SPEED_COMMON_ARGS    Args for MAPPO_aaai_speed. Defaults to obstacle_num=0.
#   ANGLE_COMMON_ARGS    Args for MAPPO_aaai_angle. Defaults to obstacle_num=0.
#   COMMON_ARGS          Backward-compatible fallback for all arg groups.
#   ACTOR_OUTPUT_GAIN    MAPPO actor output gain. Defaults to 0.01.
#   TRAIN_BASE           true/false. If false, set AAAI_BASE_PATH or use latest checkpoint.
#   AAAI_BASE_PATH       Existing MAPPO_aaai model directory containing mappo.pth.
#   LOG_ROOT             Directory for tee logs.
#   CONSTRAINTS          Space-separated suffixes. Defaults to "cbf speed angle".

cd "$(dirname "$0")/.."

ACTOR_OUTPUT_GAIN="${ACTOR_OUTPUT_GAIN:-0.01}"
TRAIN_BASE="${TRAIN_BASE:-true}"
CONSTRAINTS="${CONSTRAINTS:-cbf speed angle}"
LOG_ROOT="${LOG_ROOT:-logs/mappo_aaai_constraints_$(date +%m%d_%H%M%S)}"

DEFAULT_SHARED_ARGS="\
--max_train_steps 10000000 \
--eval_freq_steps 200000 \
--save_model_freq_steps 1000000 \
--num_env_workers 8 \
--rollout_length 256 \
--mini_batch_size 2048 \
--ppo_epochs 5 \
--lr_a 5e-4 \
--lr_c 5e-4 \
--gamma 0.99 \
--worker_torch_threads 1"

DEFAULT_BASE_ARGS="--obstacle_num 0 ${DEFAULT_SHARED_ARGS}"
DEFAULT_CBF_ARGS="--obstacle_num 3 ${DEFAULT_SHARED_ARGS}"
DEFAULT_SPEED_ARGS="--obstacle_num 0 ${DEFAULT_SHARED_ARGS}"
DEFAULT_ANGLE_ARGS="--obstacle_num 0 --angle_cover 100 --r_cover 0.25 ${DEFAULT_SHARED_ARGS}"

BASE_COMMON_ARGS="${BASE_COMMON_ARGS:-${COMMON_ARGS:-$DEFAULT_BASE_ARGS}}"
CBF_COMMON_ARGS="${CBF_COMMON_ARGS:-${COMMON_ARGS:-$DEFAULT_CBF_ARGS}}"
SPEED_COMMON_ARGS="${SPEED_COMMON_ARGS:-${COMMON_ARGS:-$DEFAULT_SPEED_ARGS}}"
ANGLE_COMMON_ARGS="${ANGLE_COMMON_ARGS:-${COMMON_ARGS:-$DEFAULT_ANGLE_ARGS}}"

mkdir -p "$LOG_ROOT"

run_with_log() {
    local name="$1"
    shift
    echo
    echo "===== ${name} ====="
    echo "Log: ${LOG_ROOT}/${name}.log"
    echo "Command: $*"
    "$@" 2>&1 | tee "${LOG_ROOT}/${name}.log"
}

latest_mappo_aaai_checkpoint() {
    find results/coverage \
        -path "*/MAPPO_aaai_FS-tar_*/model/steps_*/mappo.pth" \
        -printf '%T@ %h\n' 2>/dev/null \
        | sort -nr \
        | head -n 1 \
        | cut -d' ' -f2-
}

echo "Repository: $(pwd)"
echo "Actor output gain: ${ACTOR_OUTPUT_GAIN}"
echo "Train base MAPPO_aaai: ${TRAIN_BASE}"
echo "Base args: ${BASE_COMMON_ARGS}"
echo "CBF args: ${CBF_COMMON_ARGS}"
echo "Speed args: ${SPEED_COMMON_ARGS}"
echo "Angle args: ${ANGLE_COMMON_ARGS}"
echo "Constraints: ${CONSTRAINTS}"
echo "Log root: ${LOG_ROOT}"

BASE_ARGS_ARRAY=($BASE_COMMON_ARGS)

if [[ "$TRAIN_BASE" == "true" || "$TRAIN_BASE" == "1" || "$TRAIN_BASE" == "yes" ]]; then
    run_with_log "MAPPO_aaai" \
        python train_mappo_aaai.py \
        --algorithm MAPPO_aaai \
        "${BASE_ARGS_ARRAY[@]}" \
        --actor_output_gain "$ACTOR_OUTPUT_GAIN"

    AAAI_BASE_PATH="$(latest_mappo_aaai_checkpoint)"
else
    AAAI_BASE_PATH="${AAAI_BASE_PATH:-$(latest_mappo_aaai_checkpoint)}"
fi

if [[ -z "${AAAI_BASE_PATH}" || ! -f "${AAAI_BASE_PATH}/mappo.pth" ]]; then
    echo "ERROR: Cannot find MAPPO_aaai checkpoint. Set AAAI_BASE_PATH to a directory containing mappo.pth." >&2
    exit 1
fi

echo
echo "Using MAPPO_aaai checkpoint: ${AAAI_BASE_PATH}"

for suffix in $CONSTRAINTS; do
    algorithm="MAPPO_aaai_${suffix}"
    case "$suffix" in
        cbf)
            CONSTRAINT_ARGS_ARRAY=($CBF_COMMON_ARGS)
            ;;
        speed)
            CONSTRAINT_ARGS_ARRAY=($SPEED_COMMON_ARGS)
            ;;
        angle)
            CONSTRAINT_ARGS_ARRAY=($ANGLE_COMMON_ARGS)
            ;;
        *)
            echo "ERROR: Unsupported constraint suffix '${suffix}'. Use cbf, speed, or angle." >&2
            exit 1
            ;;
    esac

    run_with_log "$algorithm" \
        python train_mappo_aaai.py \
        --algorithm "$algorithm" \
        "${CONSTRAINT_ARGS_ARRAY[@]}" \
        --actor_output_gain "$ACTOR_OUTPUT_GAIN" \
        --load_old_model true \
        --load_path "$AAAI_BASE_PATH"
done

echo
echo "All requested MAPPO_aaai constraint runs finished."
