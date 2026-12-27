"""Step 2 (Wan) - extract one frame per latent frame and segment the object.

Grounding DINO finds the object in the first frame from its name and SAM 2 tracks it.

    python preprocessing/segment_object_wan.py --dir data/wan/bench --object "wooden bench"

Writes <dir>/frames/*.png, <dir>/masks/*.png and <dir>/masks_preview.jpg.
"""
import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image
from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                          Sam2VideoModel, Sam2VideoProcessor)


# The memory-efficient float32 kernel was measured to be inaccurate on some RTX PRO 6000
# (Blackwell) setups with torch 2.7.1. bf16 attention uses the flash kernel and is unaffected.
torch.backends.cuda.enable_mem_efficient_sdp(False)

class Segmenter:
    def __init__(self, dino="IDEA-Research/grounding-dino-base", sam="facebook/sam2.1-hiera-large", device="cuda"):
        self.device = device
        self.dp = AutoProcessor.from_pretrained(dino)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(dino).to(device)
        self.sp = Sam2VideoProcessor.from_pretrained(sam)
        self.sam = Sam2VideoModel.from_pretrained(sam, dtype=torch.bfloat16).to(device)

    @torch.no_grad()
    def __call__(self, frames, name):
        im = Image.fromarray(frames[0])
        inp = self.dp(images=im, text=name.lower().rstrip(".") + ".", return_tensors="pt").to(self.device)
        det = self.dp.post_process_grounded_object_detection(
            self.dino(**inp), inp.input_ids, threshold=0.25, text_threshold=0.25,
            target_sizes=[im.size[::-1]])[0]
        assert len(det["scores"]), f"'{name}' was not found in the first frame"
        best = int(det["scores"].argmax())
        box = det["boxes"][best].tolist()
        print(f"{name}: score {det['scores'][best]:.2f}, box {[round(b) for b in box]}")
        sess = self.sp.init_video_session(video=list(frames), inference_device=self.device, dtype=torch.bfloat16)
        self.sp.add_inputs_to_inference_session(sess, frame_idx=0, obj_ids=1, input_boxes=[[box]])
        self.sam(inference_session=sess, frame_idx=0)
        masks = np.zeros(frames.shape[:3], bool)
        for out in self.sam.propagate_in_video_iterator(sess):
            m = self.sp.post_process_masks([out.pred_masks], original_sizes=[frames.shape[1:3]], binarize=True)[0]
            masks[out.frame_idx] = m[0, 0].cpu().numpy()
        return masks


def run(seg, d, name):
    video = iio.imread(d / "video.mp4")
    frames = video[::4]  # Wan: latent frame t ends at video frame 4t
    masks = seg(frames, name)
    for sub in ("frames", "masks"):
        (d / sub).mkdir(exist_ok=True)
    for i, (f, m) in enumerate(zip(frames, masks)):
        Image.fromarray(f).save(d / "frames" / f"{i:04d}.png")
        Image.fromarray(m.astype(np.uint8) * 255).save(d / "masks" / f"{i:04d}.png")
    pick = np.linspace(0, len(frames) - 1, 4).astype(int)
    vis = [np.where(masks[i][..., None], frames[i] * 0.5 + np.array([255, 40, 40]) * 0.5, frames[i]) for i in pick]
    Image.fromarray(np.concatenate(vis, 1).astype(np.uint8)).resize((1664, 240)).save(d / "masks_preview.jpg")
    print(f"{d.name}: {len(frames)} frames, object covers {masks.mean():.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--object", required=True)
    p.add_argument("--dino", default="IDEA-Research/grounding-dino-base")
    p.add_argument("--sam", default="facebook/sam2.1-hiera-large")
    a = p.parse_args()
    run(Segmenter(a.dino, a.sam), Path(a.dir), a.object)
