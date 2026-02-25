#!/usr/bin/env bash
# Step 3 – Run Lang-SAM to segment the target object in every frame
# Masks are saved in <frame_dir>/sam-masks-<object_name>/
#
# Edit INPUT_DIR and OBJECT_NAME to match your scene.
#
# Usage:
#   bash scripts/step3_run_sam.sh

set -euo pipefail

# Directory that contains the extracted frames (output of step 2)
INPUT_DIR="./data/output_videos/sample_0000/video"

# Natural-language description of the object to segment
OBJECT_NAME="pool table"

python preprocessing/run_sam.py \
    --input_dir "$INPUT_DIR" \
    --object_name "$OBJECT_NAME"
