#!/usr/bin/env bash
# Step 2 – Extract frames from a generated video
# Frames are stored in <video_name>/ and used by Lang-SAM and DUSt3R.
#
# Usage:
#   bash scripts/step2_extract_frames.sh <path/to/video.mp4> <num_frames>
#
# Example:
#   bash scripts/step2_extract_frames.sh ./data/output_videos/sample_0000/video.mp4 17

set -euo pipefail

VIDEO_PATH="${1:?Please supply the path to the source video}"
NUM_FRAMES="${2:-17}"

python preprocessing/split_video_to_images.py "$VIDEO_PATH" "$NUM_FRAMES"
echo "Frames saved to: ${VIDEO_PATH%.mp4}/"
