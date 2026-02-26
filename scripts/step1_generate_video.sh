#!/usr/bin/env bash
# Step 1 – Generate a source video with Open-Sora and save the latent trajectory.
#
# generate_video.py runs the full denoising loop and saves:
#   <OUTPUT_DIR>/sample_0000/video.mp4  – decoded video
#   <OUTPUT_DIR>/sample_0000/zs.pt      – latent trajectory required by VideoHandles
#
# Usage:
#   bash scripts/step1_generate_video.sh

set -euo pipefail

PROMPT="A person playing pool"
OUTPUT_DIR="./data/output_videos"
RESOLUTION="240p"
ASPECT_RATIO="1:1"
NUM_FRAMES="2s"
DIT_PATH="hpcai-tech/OpenSora-STDiT-v3"
VAE_PATH="hpcai-tech/OpenSora-VAE-v1.2"
SEED=63
AES=15
FLOW=2

python generate_video.py \
    --resolution "$RESOLUTION" \
    --aspect_ratio "$ASPECT_RATIO" \
    --num_frames "$NUM_FRAMES" \
    --aes "$AES" \
    --flow "$FLOW" \
    --prompt "$PROMPT" \
    --save_dir "$OUTPUT_DIR" \
    --seed "$SEED" \
    --dit_path "$DIT_PATH" \
    --vae_path "$VAE_PATH"
