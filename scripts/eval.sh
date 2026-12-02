#!/usr/bin/env bash
# Evaluate restored images on the paper benchmarks.
# Usage:
#   CUDA_VISIBLE_DEVICES=0 DATASET=celeba bash scripts/eval.sh
#   CUDA_VISIBLE_DEVICES=0 DATASET=wider bash scripts/eval.sh
#   CUDA_VISIBLE_DEVICES=0 DATASET=lfw bash scripts/eval.sh
set -euo pipefail

cd "$(dirname "$0")/.."

DATASET=${DATASET:-celeba}

case "$DATASET" in
    celeba)
        DEFAULT_SR_DIR="outputs/inference/driftir_celeba/trajectory-diffstepsddim20-temp0.95_ema_evaluate/sr_images"
        DEFAULT_REF_DIR="data/datasets/CelebA-Test/HR"
        DEFAULT_METRICS="psnr ssim lpips dists fid deg lmd"
        ;;
    wider)
        DEFAULT_SR_DIR="outputs/inference/driftir_wider/trajectory-diffstepsddim20-temp0.95_ema_evaluate/sr_images"
        DEFAULT_REF_DIR="data/datasets/WIDER-Test"
        DEFAULT_METRICS="niqe lmd"
        ;;
    lfw)
        DEFAULT_SR_DIR="outputs/inference/driftir_lfw/trajectory-diffstepsddim20-temp0.95_ema_evaluate/sr_images"
        DEFAULT_REF_DIR="data/datasets/LFW-Test"
        DEFAULT_METRICS="niqe lmd"
        ;;
    *)
        echo "Unsupported DATASET='$DATASET'. Expected one of: celeba, wider, lfw." >&2
        exit 1
        ;;
esac

PYTHON=${PYTHON:-python}
SR_DIR=${SR_DIR:-$DEFAULT_SR_DIR}
REF_DIR=${REF_DIR:-$DEFAULT_REF_DIR}
METRICS=${METRICS:-$DEFAULT_METRICS}
DLIB_PREDICTOR=${DLIB_PREDICTOR:-}
DEVICE=${DEVICE:-cuda:0}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-8}
OUT_JSON=${OUT_JSON:-}

read -r -a metric_list <<< "$METRICS"

args=(
    eval_metrics.py
    --sr_dir "$SR_DIR"
    --ref_dir "$REF_DIR"
    --metrics "${metric_list[@]}"
    --device "$DEVICE"
    --batch_size "$BATCH_SIZE"
    --num_workers "$NUM_WORKERS"
)

if [[ -n "$DLIB_PREDICTOR" ]]; then
    args+=(--dlib_predictor "$DLIB_PREDICTOR")
fi

if [[ -n "$OUT_JSON" ]]; then
    args+=(--out_json "$OUT_JSON")
fi

"$PYTHON" "${args[@]}"
