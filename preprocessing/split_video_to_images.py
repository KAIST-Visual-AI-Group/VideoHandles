"""Split a video file into individual PNG frames.

Usage:
    python preprocessing/split_video_to_images.py <video_path> <num_frames>

Example:
    python preprocessing/split_video_to_images.py ./data/output_videos/sample_0000/video.mp4 17

Frames are saved to <video_path without .mp4>/ as frame=XXXX.png.
"""
import os
import sys

import numpy as np
import torchvision.io as io
import torchvision.transforms.functional as TF
from PIL import Image

INPUT_VIDEO_PATH = sys.argv[1]
NUM_FRAMES = int(sys.argv[2])
print(f"[*] NUM_FRAMES: {NUM_FRAMES}")

vframes, _, _ = io.read_video(INPUT_VIDEO_PATH, pts_unit="sec", output_format="TCHW")

# Center-crop to square and resize to 320×320
H, W = vframes.shape[2], vframes.shape[3]
min_size = min(H, W)
vframes = TF.center_crop(vframes, [min_size, min_size])
vframes = TF.resize(vframes, [320, 320], antialias=True)

# Uniformly sample NUM_FRAMES from the clip
frame_idx = np.linspace(0, vframes.shape[0] - 1, NUM_FRAMES).round().astype(int)
vframes = vframes[frame_idx]

# Save frames
out_dir = INPUT_VIDEO_PATH[:-4]  # strip .mp4
os.makedirs(out_dir, exist_ok=True)
for fi in range(vframes.shape[0]):
    frame = vframes[fi]
    frame_pil = Image.fromarray(frame.permute(1, 2, 0).numpy())
    out_path = os.path.join(out_dir, f"frame={fi:04d}.png")
    frame_pil.save(out_path)
    print(f"Saved {out_path}")
