#!/usr/bin/env bash
set -euo pipefail

# Run MAPPO_aaai or SPO_aaai first, then train its three positive-transfer
# constraint variants from the same matching AAAI checkpoint.
#
# Usage:
#   bash scripts/train_mappo_aaai_constraints.sh
#
# Optional environment variables:
#   BASE_COMMON_ARGS     Args for MAPPO_aaai. Defaults to obstacle_num=0.
#   CBF_COMMON_ARGS      Args for MAPPO_aaai_cbf. Defaults to obstacle_num=3.
#   SPEED_COMMON_ARGS    Args for MAPPO_aaai_speed. Defaults to obstacle_num=0;
#                        speed is optional and is not in the default curriculum.
#   ANGLE_COMMON_ARGS    Args for MAPPO_aaai_angle. Defaults to r_cover=0.30,
#                        angle_cover=100.
#   RANGE_COMMON_ARGS    Args for MAPPO_aaai_range. Defaults to r_cover=0.25,
#                        angle_cover=120.
#   COMMON_ARGS          Backward-compatible fallback for all arg groups.
#   ALGORITHM_FAMILY     MAPPO or SPO. Defaults to MAPPO.
#   ACTOR_OUTPUT_GAIN    Actor output gain. Defaults to 0.01.
#   TRAIN_BASE           true/false. If false, set AAAI_BASE_PATH or use latest checkpoint.
#   AAAI_BASE_PATH       Existing AAAI model directory containing its checkpoint.
#   LOG_ROOT             Directory for tee logs.
#   CONSTRAINTS          Space-separated suffixes. Defaults to "angle range cbf".
#                        Supported values: angle, range, cbf, speed.

cd "$(dirname "$0")/.."

ACTOR_OUTPUT_GAIN="${ACTOR_OUTPUT_GAIN:-0.01}"
ALGORITHM_FAMILY="${ALGORITHM_FAMILY:-MAPPO}"
TRAIN_BASE="${TRAIN_BASE:-true}"
CONSTRAINTS="${CONSTRAINTS:-angle range cbf}"
FAMILY_LOWER="$(printf '%s' "$ALGORITHM_FAMILY" | tr '[:upper:]' '[:lower:]')"
CHECKPOINT_FILENAME="${FAMILY_LOWER}.pth"
LOG_ROOT="${LOG_ROOT:-logs/${FAMILY_LOWER}_aaai_constraints_$(date +%m%d_%H%M%S)}"

if [[ "$ALGORITHM_FAMILY" != "MAPPO" && "$ALGORITHM_FAMILY" != "SPO" ]]; then
    echo "ERROR: ALGORITHM_FAMILY must be MAPPO or SPO." >&2
    exit 1
fi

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
DEFAULT_ANGLE_ARGS="--obstacle_num 0 --angle_cover 100 --r_cover 0.30 ${DEFAULT_SHARED_ARGS}"
DEFAULT_RANGE_ARGS="--obstacle_num 0 --angle_cover 120 --r_cover 0.25 ${DEFAULT_SHARED_ARGS}"

BASE_COMMON_ARGS="${BASE_COMMON_ARGS:-${COMMON_ARGS:-$DEFAULT_BASE_ARGS}}"
CBF_COMMON_ARGS="${CBF_COMMON_ARGS:-${COMMON_ARGS:-$DEFAULT_CBF_ARGS}}"
SPEED_COMMON_ARGS="${SPEED_COMMON_ARGS:-${COMMON_ARGS:-$DEFAULT_SPEED_ARGS}}"
ANGLE_COMMON_ARGS="${ANGLE_COMMON_ARGS:-${COMMON_ARGS:-$DEFAULT_ANGLE_ARGS}}"
RANGE_COMMON_ARGS="${RANGE_COMMON_ARGS:-${COMMON_ARGS:-$DEFAULT_RANGE_ARGS}}"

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

latest_aaai_checkpoint() {
    find results/coverage \
        -path "*/${ALGORITHM_FAMILY}_aaai_FS-tar_*/model/steps_*/${CHECKPOINT_FILENAME}" \
        -printf '%T@ %h\n' 2>/dev/null \
        | sort -nr \
        | head -n 1 \
        | cut -d' ' -f2-
}

echo "Repository: $(pwd)"
echo "Algorithm family: ${ALGORITHM_FAMILY}"
echo "Actor output gain: ${ACTOR_OUTPUT_GAIN}"
echo "Train base ${ALGORITHM_FAMILY}_aaai: ${TRAIN_BASE}"
echo "Base args: ${BASE_COMMON_ARGS}"
echo "CBF args: ${CBF_COMMON_ARGS}"
echo "Speed args: ${SPEED_COMMON_ARGS}"
echo "Angle args: ${ANGLE_COMMON_ARGS}"
echo "Range args: ${RANGE_COMMON_ARGS}"
echo "Constraints: ${CONSTRAINTS}"
echo "Log root: ${LOG_ROOT}"

BASE_ARGS_ARRAY=($BASE_COMMON_ARGS)

if [[ "$TRAIN_BASE" == "true" || "$TRAIN_BASE" == "1" || "$TRAIN_BASE" == "yes" ]]; then
    run_with_log "${ALGORITHM_FAMILY}_aaai" \
        python train_on_policy.py \
        --algorithm "${ALGORITHM_FAMILY}_aaai" \
        "${BASE_ARGS_ARRAY[@]}" \
        --actor_output_gain "$ACTOR_OUTPUT_GAIN"

    AAAI_BASE_PATH="$(latest_aaai_checkpoint)"
else
    AAAI_BASE_PATH="${AAAI_BASE_PATH:-$(latest_aaai_checkpoint)}"
fi

if [[ -z "${AAAI_BASE_PATH}" || ! -f "${AAAI_BASE_PATH}/${CHECKPOINT_FILENAME}" ]]; then
    echo "ERROR: Cannot find ${ALGORITHM_FAMILY}_aaai checkpoint. Set AAAI_BASE_PATH to a directory containing ${CHECKPOINT_FILENAME}." >&2
    exit 1
fi

echo
echo "Using ${ALGORITHM_FAMILY}_aaai checkpoint: ${AAAI_BASE_PATH}"

for suffix in $CONSTRAINTS; do
    algorithm="${ALGORITHM_FAMILY}_aaai_${suffix}"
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
        range)
            CONSTRAINT_ARGS_ARRAY=($RANGE_COMMON_ARGS)
            ;;
        *)
            echo "ERROR: Unsupported constraint suffix '${suffix}'. Use angle, range, cbf, or speed." >&2
            exit 1
            ;;
    esac

    run_with_log "$algorithm" \
        python train_on_policy.py \
        --algorithm "$algorithm" \
        "${CONSTRAINT_ARGS_ARRAY[@]}" \
        --actor_output_gain "$ACTOR_OUTPUT_GAIN" \
        --load_old_model true \
        --load_path "$AAAI_BASE_PATH"
done

echo
echo "All requested ${ALGORITHM_FAMILY}_aaai constraint runs finished."
