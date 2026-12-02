#!/usr/bin/env bash
# Run static cosine-schedule baseline inference for DriftIR.
# Example:
#   DATASET=celeba NUM_ITER=64 bash scripts/infer_static.sh
set -euo pipefail

cd "$(dirname "$0")/.."

DATASET=${DATASET:-celeba}

case "$DATASET" in
    celeba)
        DEFAULT_LR_DATA_PATH="data/datasets/CelebA-Test/LR"
        ;;
    wider)
        DEFAULT_LR_DATA_PATH="data/datasets/WIDER-Test"
        ;;
    lfw)
        DEFAULT_LR_DATA_PATH="data/datasets/LFW-Test"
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
OUTPUT_DIR=${OUTPUT_DIR:-outputs/inference/driftir_static_${DATASET}}

NUM_ITER=${NUM_ITER:-64}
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
    --num_iter "$NUM_ITER" \
    --temperature "$TEMPERATURE" \
    --cfg_scale "$CFG_SCALE" \
    --only_lr_test \
    --lr_data_path "$LR_DATA_PATH" \
    --use_lr_inject \
    --use_rope \
    --use_mse_loss \
    --no_dynamic_inference \
    --output_dir "$OUTPUT_DIR"
