#!/usr/bin/env bash
# Step 4 – Run DUSt3R to build a 3-D point-cloud from the video frames
# and project the 2-D SAM mask to 3-D.
# Output: <frame_dir>/3d_mask.pkl
#
# Download the DUSt3R checkpoint first:
#   wget https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth \
#       -P ./checkpoints/
#
# Usage:
#   bash scripts/step4_run_dust3r.sh

set -euo pipefail

# Directory containing extracted frames (same as step 3)
FRAME_DIR="./data/output_videos/sample_0000/video"

# DUSt3R checkpoint
WEIGHTS="./checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"

python preprocessing/run_dust3r.py \
    --input_folder "$FRAME_DIR" \
    --weights_path "$WEIGHTS" \
    --H 512 \
    --W 512
