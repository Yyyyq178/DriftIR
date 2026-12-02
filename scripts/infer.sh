#!/usr/bin/env bash
# Run trajectory-drift-guided dynamic inference for DriftIR.
# Dataset presets (override any parameter via environment variables):
#   DATASET=celeba bash scripts/infer.sh   # CelebA-Test (default: 0.5 -> 2.0, window 20:10)
#   DATASET=wider  bash scripts/infer.sh   # WIDER-Test  (default: 0.5 -> 1.0, window 20:10)
#   DATASET=lfw    bash scripts/infer.sh   # LFW-Test    (default: 0.3 -> 1.0, window 20:10)
set -euo pipefail

cd "$(dirname "$0")/.."

DATASET=${DATASET:-celeba}

case "$DATASET" in
    celeba)
        DEFAULT_LR_DATA_PATH="data/datasets/CelebA-Test/LR"
        DEFAULT_OUTPUT_DIR="outputs/inference/driftir_celeba"
        DEFAULT_DRIFT_THRESHOLD_START=0.5
        DEFAULT_DRIFT_THRESHOLD_END=2.0
        DEFAULT_DRIFT_RAMP_ROUNDS=5.0
        DEFAULT_MIN_COMMIT_FRACTION=0.05
        DEFAULT_TRAJECTORY_WINDOW="20:10"
        ;;
    wider)
        DEFAULT_LR_DATA_PATH="data/datasets/WIDER-Test"
        DEFAULT_OUTPUT_DIR="outputs/inference/driftir_wider"
        DEFAULT_DRIFT_THRESHOLD_START=0.5
        DEFAULT_DRIFT_THRESHOLD_END=1.0
        DEFAULT_DRIFT_RAMP_ROUNDS=5.0
        DEFAULT_MIN_COMMIT_FRACTION=0.05
        DEFAULT_TRAJECTORY_WINDOW="20:10"
        ;;
    lfw)
        DEFAULT_LR_DATA_PATH="data/datasets/LFW-Test"
        DEFAULT_OUTPUT_DIR="outputs/inference/driftir_lfw"
        DEFAULT_DRIFT_THRESHOLD_START=0.3
        DEFAULT_DRIFT_THRESHOLD_END=1.0
        DEFAULT_DRIFT_RAMP_ROUNDS=5.0
        DEFAULT_MIN_COMMIT_FRACTION=0.05
        DEFAULT_TRAJECTORY_WINDOW="20:10"
        ;;
    *)
        echo "Unsupported DATASET='$DATASET'. Expected one of: celeba, wider, lfw." >&2
        exit 1
        ;;
esac

TORCHRUN=${TORCHRUN:-torchrun}
NUM_GPUS=${NUM_GPUS:-1}
MASTER_PORT=${MASTER_PORT:-29504}

CHECKPOINT_PATH=${CHECKPOINT_PATH:-pretrained_models/driftir_large.pth}
VAE_PATH=${VAE_PATH:-pretrained_models/kl16.ckpt}
LR_DATA_PATH=${LR_DATA_PATH:-$DEFAULT_LR_DATA_PATH}
OUTPUT_DIR=${OUTPUT_DIR:-$DEFAULT_OUTPUT_DIR}
TRAJECTORY_STATS_PATH=${TRAJECTORY_STATS_PATH:-pretrained_models/confidence_stats.npz}

DRIFT_THRESHOLD_START=${DRIFT_THRESHOLD_START:-$DEFAULT_DRIFT_THRESHOLD_START}
DRIFT_THRESHOLD_END=${DRIFT_THRESHOLD_END:-$DEFAULT_DRIFT_THRESHOLD_END}
DRIFT_RAMP_ROUNDS=${DRIFT_RAMP_ROUNDS:-$DEFAULT_DRIFT_RAMP_ROUNDS}
MIN_COMMIT_FRACTION=${MIN_COMMIT_FRACTION:-$DEFAULT_MIN_COMMIT_FRACTION}
MIN_COMMIT_SCOPE=${MIN_COMMIT_SCOPE:-per_image}
TRAJECTORY_WINDOW=${TRAJECTORY_WINDOW:-$DEFAULT_TRAJECTORY_WINDOW}

TIMESTEP_RESPACING=${TIMESTEP_RESPACING:-ddim20}
TEMPERATURE=${TEMPERATURE:-0.95}
CFG_SCALE=${CFG_SCALE:-1.0}
EVAL_BSZ=${EVAL_BSZ:-16}
SEED=${SEED:-1}

"$TORCHRUN" \
    --nproc_per_node="$NUM_GPUS" \
    --master_port="$MASTER_PORT" \
    main_mar.py \
    --model mar_large \
    --diffloss_d 6 \
    --diffloss_w 1024 \
    --timestep_respacing "$TIMESTEP_RESPACING" \
    --vae_path "$VAE_PATH" \
    --vae_embed_dim 16 \
    --vae_stride 16 \
    --patch_size 1 \
    --eval_bsz "$EVAL_BSZ" \
    --img_size 512 \
    --seed "$SEED" \
    --resume "$CHECKPOINT_PATH" \
    --evaluate \
    --temperature "$TEMPERATURE" \
    --cfg_scale "$CFG_SCALE" \
    --only_lr_test \
    --lr_data_path "$LR_DATA_PATH" \
    --use_lr_inject \
    --use_rope \
    --use_mse_loss \
    --use_dynamic_inference \
    --drift_threshold_start "$DRIFT_THRESHOLD_START" \
    --drift_threshold_end "$DRIFT_THRESHOLD_END" \
    --drift_ramp_rounds "$DRIFT_RAMP_ROUNDS" \
    --min_commit_fraction "$MIN_COMMIT_FRACTION" \
    --min_commit_scope "$MIN_COMMIT_SCOPE" \
    --trajectory_window "$TRAJECTORY_WINDOW" \
    --trajectory_stats_path "$TRAJECTORY_STATS_PATH" \
    --output_dir "$OUTPUT_DIR"
