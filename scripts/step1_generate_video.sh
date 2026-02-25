#!/usr/bin/env bash
# Step 1 – Generate a source video with Open-Sora
# The latent tensors (zs.pt) saved during generation are required for
# the VideoHandles editing step (step 4).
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

# Run Open-Sora inference — this saves both the decoded video and the
# latent trajectory (zs.pt) needed by VideoHandles.
python -m opensora.inference \
    --resolution "$RESOLUTION" \
    --aspect-ratio "$ASPECT_RATIO" \
    --num-frames "$NUM_FRAMES" \
    --aes "$AES" \
    --flow "$FLOW" \
    --prompt "$PROMPT" \
    --save-dir "$OUTPUT_DIR" \
    --seed "$SEED" \
    --dit-path "$DIT_PATH" \
    --vae-path "$VAE_PATH" \
    --save-latents   # saves zs.pt alongside each video sample
