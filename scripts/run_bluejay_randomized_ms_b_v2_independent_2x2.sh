#!/usr/bin/env bash
# Run four independent two-rank jobs as two waves on Bluejay's four GPUs.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-$REPO/accel_conf.yml}"
CONFIG_ROOT="$REPO/configs/experiments/randomized_ms_b_v2_independent_2x2/balls"
OUTPUT_ROOT="$REPO/outputs/randomized_ms_b_v2_independent_2x2"
LOG_ROOT="${LOG_ROOT:-$OUTPUT_ROOT/launcher_logs}"
MODE=fresh
DRY_RUN=0

usage() {
    echo "usage: bash $0 [--dry-run] [--smoke | --resume]"
}

for argument in "$@"; do
    case "$argument" in
        --dry-run) DRY_RUN=1 ;;
        --smoke)
            [[ "$MODE" == fresh ]] || { usage >&2; exit 2; }
            MODE=smoke
            ;;
        --resume)
            [[ "$MODE" == fresh ]] || { usage >&2; exit 2; }
            MODE=resume
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $argument" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -x "$PYTHON_BIN" ]] || { echo "missing Python: $PYTHON_BIN" >&2; exit 1; }
[[ -x "$ACCELERATE_BIN" ]] || { echo "missing Accelerate: $ACCELERATE_BIN" >&2; exit 1; }
[[ -f "$ACCELERATE_CONFIG" ]] || { echo "missing Accelerate config: $ACCELERATE_CONFIG" >&2; exit 1; }

if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ -d "$REPO/data/BALLS_INTERACTION" ]] || {
        echo "missing dataset: $REPO/data/BALLS_INTERACTION" >&2
        exit 1
    }
    GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
    if [[ "$GPU_COUNT" -lt 4 ]]; then
        echo "Bluejay launcher requires at least four visible GPUs; found $GPU_COUNT" >&2
        exit 1
    fi
fi

"$PYTHON_BIN" \
    "$REPO/experiments/generate_randomized_ms_b_v2_independent_2x2.py" \
    --check

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$LOG_ROOT"
REVISION="$(git -C "$REPO" rev-parse HEAD)"

prepared_config() {
    local cell="$1"
    local base_config="$CONFIG_ROOT/$cell/seed_0.json"
    local destination
    [[ -f "$base_config" ]] || { echo "missing config: $base_config" >&2; return 1; }
    if [[ "$MODE" == fresh ]]; then
        echo "$base_config"
        return
    fi
    destination="$OUTPUT_ROOT/launcher_configs/$MODE/$cell.json"
    if [[ "$DRY_RUN" -eq 0 ]]; then
        local command=(
            "$PYTHON_BIN"
            "$REPO/experiments/prepare_bluejay_randomized_ms_v2_run.py"
            --config "$base_config"
            --mode "$MODE"
            --destination "$destination"
        )
        if [[ "$MODE" == smoke ]]; then
            command+=(
                --smoke-output-dir
                "$OUTPUT_ROOT/smoke/balls/$cell/seed_0/stage1"
            )
        fi
        "${command[@]}" >/dev/null
    fi
    echo "$destination"
}

run_job() {
    local cell="$1"
    local gpu_pair="$2"
    local port="$3"
    local config
    local output_dir="$OUTPUT_ROOT/balls/$cell/seed_0/stage1"
    local log_file="$LOG_ROOT/${STAMP}_${cell}_${MODE}.log"
    config="$(prepared_config "$cell")"

    if [[ "$MODE" == fresh && -d "$output_dir" ]]; then
        if find "$output_dir" -mindepth 1 -print -quit | grep -q .; then
            echo "refusing to overwrite non-empty output: $output_dir" >&2
            echo "use --resume if stage1_sparse_ms_last.pth exists" >&2
            return 1
        fi
    fi

    local command=(
        "$ACCELERATE_BIN" launch
        --config_file "$ACCELERATE_CONFIG"
        --multi_gpu
        --num_processes 2
        --gpu_ids all
        --mixed_precision no
        --main_process_port "$port"
        "$REPO/train_ddlp_accelerate.py"
        -d "$config"
    )
    printf '[plan] cell=%s GPUs=%s port=%s mode=%s\n' \
        "$cell" "$gpu_pair" "$port" "$MODE"
    printf '[command] CUDA_VISIBLE_DEVICES=%s PYTHONNOUSERSITE=1' "$gpu_pair"
    printf ' %q' "${command[@]}"
    printf '\n'
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return
    fi

    {
        printf 'revision=%s\ncell=%s\ngpus=%s\nport=%s\nmode=%s\n' \
            "$REVISION" "$cell" "$gpu_pair" "$port" "$MODE"
        CUDA_VISIBLE_DEVICES="$gpu_pair" PYTHONNOUSERSITE=1 \
            "${command[@]}"
    } >"$log_file" 2>&1
    echo "[done] $cell log=$log_file"
}

run_wave() {
    local wave="$1"
    local cell_a="$2"
    local cell_b="$3"
    local port_a="$4"
    local port_b="$5"
    echo "[wave $wave] starting $cell_a and $cell_b"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        run_job "$cell_a" 0,1 "$port_a"
        run_job "$cell_b" 2,3 "$port_b"
        return
    fi

    run_job "$cell_a" 0,1 "$port_a" &
    local pid_a=$!
    run_job "$cell_b" 2,3 "$port_b" &
    local pid_b=$!
    local status_a=0
    local status_b=0
    wait "$pid_a" || status_a=$?
    wait "$pid_b" || status_b=$?
    if [[ "$status_a" -ne 0 || "$status_b" -ne 0 ]]; then
        echo "wave $wave failed: $cell_a=$status_a $cell_b=$status_b" >&2
        return 1
    fi
    echo "[wave $wave] complete"
}

run_wave 1 B-Full-Abrupt-v2 B-Pos-Abrupt 29601 29602
run_wave 2 B-Full-Gentle B-Pos-Gentle 29603 29604
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "dry-run validated all four randomized-shooting-v2 launch plans"
else
    echo "all four randomized-shooting-v2 jobs completed"
fi
