#!/usr/bin/env bash
# Step 5 – Run VideoHandles to edit (translate / rotate) the target object
#
# VideoHandles algorithm (guided_denoising_from_traj):
#   1. Loads the source video latents (zs.pt) from Open-Sora inversion.
#   2. Computes 3-D correspondences from the DUSt3R point cloud and 2-D SAM masks.
#   3. Transfers diffusion features in 3-D space according to the desired transform.
#   4. Guides denoising with the transferred features to generate the edited video.
#
# Edit the variables below to match your scene.
#
# Usage:
#   bash scripts/step5_edit_video.sh

set -euo pipefail

# ── Paths ────────────────────────────────────────────────────────────────────
# Path to the latent file saved by Open-Sora (step 1)
SRC_ZTS_PATH="./data/output_videos/sample_0000/zs.pt"

# Text prompt that was used to generate the source video
PROMPT="A person playing pool"

OUTPUT_DIR="./outputs"

# ── Object transform ─────────────────────────────────────────────────────────
# Translation: positive x → right, positive y → up, positive z → forward
TX=0.3
TY=0.0
TZ=0.0

# Rotation: axis (unit vector) and angle in degrees
ROT_AXIS="0 1 0"
ROT_ANGLE=0.0

# ── Model checkpoints ────────────────────────────────────────────────────────
DIT_PATH="hpcai-tech/OpenSora-STDiT-v3"
VAE_PATH="hpcai-tech/OpenSora-VAE-v1.2"

# ── Memory ───────────────────────────────────────────────────────────────────
# Uncomment to enable gradient checkpointing (trades compute for ~30 % less VRAM).
# Recommended for GPUs with ≤ 48 GB, required for GPUs with < 40 GB.
# GRADIENT_CHECKPOINTING="--gradient_checkpointing"

# ── Hyper-parameters (paper defaults) ────────────────────────────────────────
LR=650
BG_LR=100
BG_MASKING_END=3
GUIDANCE_END=20
BG_SCHEDULING=9
BG_PATCH_SIZE=3

TAG="translation_x${TX}"

python inference/edit_video.py \
    --device 0 \
    --cfg_path configs/inference/sample.py \
    --dit_path "$DIT_PATH" \
    --vae_path "$VAE_PATH" \
    --resolution 240p \
    --aspect_ratio 1:1 \
    --num_frames 2s \
    --aes 15 \
    --flow 2 \
    --start_from_same_zT \
    --src_zts_path "$SRC_ZTS_PATH" \
    --prompt "$PROMPT" \
    --output_top_dir "$OUTPUT_DIR" \
    --tag "$TAG" \
    --tx "$TX" \
    --ty "$TY" \
    --tz "$TZ" \
    --rot_axis $ROT_AXIS \
    --rot_angle "$ROT_ANGLE" \
    --lr "$LR" \
    --bg_lr "$BG_LR" \
    --bg_masking_end "$BG_MASKING_END" \
    --guidance_end "$GUIDANCE_END" \
    --bg_scheduling "$BG_SCHEDULING" \
    --bg_patch_size "$BG_PATCH_SIZE" \
    --guidance_type feature \
    --feature_type query key value \
    --feature_block_start_idx 0 \
    --feature_block_end_idx 14 \
    --pc_mask_method sam_max_filter \
    --occlusion_aware 1 \
    --use_null_for_orig 1 \
    --use_fg_attn_map 1 \
    --orig_obj_random_init 1 \
    --save_image_together \
    ${GRADIENT_CHECKPOINTING:-}
