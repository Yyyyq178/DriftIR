#!/usr/bin/env bash
# Train DriftIR on high-resolution training images with online degradation.
# Example:
#   NUM_GPUS=2 HR_DATA_PATH=data/training OUTPUT_DIR=outputs/checkpoints/driftir_large_600k bash scripts/train.sh
set -euo pipefail

cd "$(dirname "$0")/.."

TORCHRUN=${TORCHRUN:-torchrun}
MASTER_PORT=${MASTER_PORT:-29501}
NUM_GPUS=${NUM_GPUS:-2}

HR_DATA_PATH=${HR_DATA_PATH:-data/training}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/checkpoints/driftir_large}
RESUME=${RESUME:-}
VAE_PATH=${VAE_PATH:-pretrained_models/kl16.ckpt}

BATCH_SIZE=${BATCH_SIZE:-16}
EPOCHS=${EPOCHS:-600}
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-1000}
NUM_WORKERS=${NUM_WORKERS:-16}
SEED=${SEED:-1}

LR=${LR:-5.0e-4}
WARMUP_EPOCHS=${WARMUP_EPOCHS:-30}
MSE_WEIGHT=${MSE_WEIGHT:-0.2}
TIMESTEP_RESPACING=${TIMESTEP_RESPACING:-ddim100}

args=(
    main_mar.py
    --model mar_large
    --diffloss_d 6
    --diffloss_w 1024
    --timestep_respacing "$TIMESTEP_RESPACING"
    --vae_path "$VAE_PATH"
    --vae_embed_dim 16
    --vae_stride 16
    --patch_size 1
    --img_size 512
    --hr_data_path "$HR_DATA_PATH"
    --output_dir "$OUTPUT_DIR"
    --epochs "$EPOCHS"
    --steps_per_epoch "$STEPS_PER_EPOCH"
    --batch_size "$BATCH_SIZE"
    --num_workers "$NUM_WORKERS"
    --seed "$SEED"
    --lr "$LR"
    --sche lin0
    --warmup_epochs "$WARMUP_EPOCHS"
    --wp 0.03
    --wp0 0.005
    --wpe 0.01
    --weight_decay 0.02
    --weight_decay_end 0.02
    --ema_rate 0.9999
    --grad_clip 1.0
    --mask_ratio_min 0.7
    --attn_dropout 0.1
    --proj_dropout 0.1
    --cfg_drop_prob 0.1
    --save_last_freq 2
    --use_lr_inject
    --lr_inject_layers all
    --lr_inject_cond_source encoder
    --use_rope
    --use_mse_loss
    --mse_weight "$MSE_WEIGHT"
    --no_dynamic_inference
)

if [[ -n "$RESUME" ]]; then
    args+=(--resume "$RESUME")
fi

"$TORCHRUN" \
    --nproc_per_node="$NUM_GPUS" \
    --master_port="$MASTER_PORT" \
    "${args[@]}"
