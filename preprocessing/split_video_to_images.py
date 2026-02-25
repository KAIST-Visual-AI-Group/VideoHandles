from opensora.datasets import video_transforms
from opensora.datasets.utils import get_transforms_video
import torchvision.io as io
import torch
import numpy as np
import os
import sys
from PIL import Image

INPUT_VIDEO_PATH = sys.argv[1]
NUM_FRAMES = int(sys.argv[2]) #102# 51
print(f"[*] NUM_FRAMES: {NUM_FRAMES}")

vframes, aframes, info = io.read_video(INPUT_VIDEO_PATH, pts_unit="sec", output_format="TCHW")

# rottate by 180 if needed
vframes = torch.flip(vframes, dims=[2,3])

# spatial resize
video_resize = video_transforms.ResizeCrop((320, 320))
vframes = video_resize(vframes)

# temporal indexing
frame_idx = np.linspace(0, vframes.shape[0] - 1, NUM_FRAMES).round()
vframes = vframes[frame_idx]

# save processed video
out_video_path = INPUT_VIDEO_PATH.replace(".mp4", "_processed.mp4")
io.write_video(out_video_path, vframes.permute(0,2,3,1), fps=24, video_codec="h264")

# save frames separately.
out_dir = os.path.join(INPUT_VIDEO_PATH[:-4])
os.makedirs(out_dir, exist_ok=True)
for fi in range(vframes.shape[0]):
    frame = vframes[fi]
    frame = Image.fromarray(frame.permute(1,2,0).numpy())
    frame.save(os.path.join(out_dir, f"frame={fi:04d}.png"))
    print(f"saved at {out_dir}/{fi}.png")

