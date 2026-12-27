"""Step 3 (Wan) - reconstruct the scene and mark the object's 3D points.

    python preprocessing/reconstruct_wan.py --dir data/wan/bench

VideoHandles only needs depth and cameras per frame, so the reconstruction model can be
swapped:
  da3     Depth Anything 3 (default). Pick the weights with --da3_model.
  vggt_omega  VGGT-Omega. Needs approved access to its checkpoint (--vggt_ckpt).

Writes <dir>/scene.npz: pts3d [N,3], pts_mask [N], pts_frame [N], w2c [T,4,4], K [T,3,3] in pixels of
the original frame, image_size (H,W).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

# The memory-efficient float32 kernel was measured to be inaccurate on some RTX PRO 6000
# (Blackwell) setups with torch 2.7.1. bf16 attention uses the flash kernel and is unaffected.
torch.backends.cuda.enable_mem_efficient_sdp(False)

DA3_MODEL = "depth-anything/DA3-GIANT-1.1"


def clean_object_depth(depth, mask, r=2):
    """Replace unreliable object depth by that of the nearest reliable object pixel.

    Depth maps blend object and background along the silhouette. Those points would
    drift away from the object once it moves, so pixels within `r` of the mask border
    or far from the object's depth range are filled from the inside.
    """
    out = depth.copy()
    for t in range(len(depth)):
        m = mask[t]
        if not m.any():
            continue
        core = ndimage.binary_erosion(m, iterations=r, border_value=1)
        if core.sum() < 0.2 * m.sum():
            core = m.copy()
        lo, mid, hi = np.percentile(depth[t][core], [10, 50, 90])
        pad = (hi - lo) + 0.02 * mid
        core &= (depth[t] > lo - pad) & (depth[t] < hi + pad)
        iy, ix = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
        fill = m & ~core
        out[t][fill] = depth[t][iy[fill], ix[fill]]
    return out


def unproject(depth, w2c, K):
    """Depth and cameras at the same resolution -> world points [T,h,w,3]."""
    T, h, w = depth.shape
    v, u = np.mgrid[:h, :w] + 0.5
    pts = []
    for t in range(T):
        cam = np.stack([(u - K[t, 0, 2]) / K[t, 0, 0], (v - K[t, 1, 2]) / K[t, 1, 1], np.ones_like(u)], -1)
        c2w = np.linalg.inv(w2c[t])
        pts.append((cam * depth[t][..., None]) @ c2w[:3, :3].T + c2w[:3, 3])
    return np.stack(pts)


def _full_frame(depth, conf, w2c34, K, size):
    """Common output for models that resize frames without cropping."""
    T, h, w = depth.shape
    w2c = np.tile(np.eye(4), (T, 1, 1))
    w2c[:, :3] = np.asarray(w2c34)[:, :3]
    scale = np.diag([size[1] / w, size[0] / h, 1.0])
    return depth, conf, w2c, np.asarray(K).astype(np.float64), scale, lambda m: np.asarray(m.resize((w, h), Image.NEAREST))


class DA3:
    def __init__(self, name=DA3_MODEL):
        from depth_anything_3.api import DepthAnything3
        self.model = DepthAnything3.from_pretrained(name).to("cuda").eval()

    def __call__(self, files, size):
        # The first view is the reference; the ray head gives the more accurate poses.
        p = self.model.inference(files, process_res=504, use_ray_pose=True, ref_view_strategy="first")
        return _full_frame(np.asarray(p.depth), np.asarray(p.conf), p.extrinsics, p.intrinsics, size)


class VGGTOmega:
    def __init__(self, ckpt):
        from vggt_omega.models import VGGTOmega as Net
        self.model = Net().to("cuda").eval()
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))

    @torch.inference_mode()
    def __call__(self, files, size):
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera
        assert 0.5 <= size[0] / size[1] <= 2.0, "VGGT-Omega would crop this aspect ratio"
        x = load_and_preprocess_images(files, image_resolution=512).to("cuda")
        out = self.model(x)
        w2c, K = encoding_to_camera(out["pose_enc"], x.shape[-2:])
        depth, conf = (out[k].float().cpu().numpy().reshape(len(files), *x.shape[-2:]) for k in ("depth", "depth_conf"))
        return _full_frame(depth, conf, w2c[0].float().cpu().numpy(), K[0].float().cpu().numpy(), size)


def run(model, d, out="scene.npz", bg_conf_percentile=5):
    files = sorted(str(f) for f in (d / "frames").glob("*.png"))
    W0, H0 = Image.open(files[0]).size
    t0 = time.time()
    # K maps to the model's pixels, `scale` from there to the original frame
    depth, conf, w2c, K, scale, fit = model(files, (H0, W0))
    masks = np.stack([fit(Image.open(f.replace("/frames/", "/masks/"))) > 127 for f in files])
    pts = unproject(clean_object_depth(depth, masks), w2c, K)
    # keep every object point, but drop the least certain background
    keep = (conf > np.percentile(conf, bg_conf_percentile)) | masks
    frame = np.broadcast_to(np.arange(len(files))[:, None, None], masks.shape)
    np.savez(d / out, pts3d=pts[keep].astype(np.float32), pts_mask=masks[keep], pts_frame=frame[keep].astype(np.int16),
             w2c=w2c.astype(np.float32), K=(scale @ K).astype(np.float32), image_size=np.array([H0, W0]))
    print(f"{d.name}: {time.time() - t0:.0f} s, {keep.sum()} points, {masks.sum()} on the object")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, nargs="+", help="one or more scene folders")
    p.add_argument("--model", default="da3", choices=["da3", "vggt_omega"])
    p.add_argument("--da3_model", default=DA3_MODEL)
    p.add_argument("--vggt_ckpt", default="weights/vggt_omega_1b_512.pt")
    p.add_argument("--out", default="scene.npz")
    a = p.parse_args()
    model = {"da3": lambda: DA3(a.da3_model), "vggt_omega": lambda: VGGTOmega(a.vggt_ckpt)}[a.model]()
    for d in a.dir:
        run(model, Path(d), a.out)
