"""3D-aware correspondences between the source video and the edited layout.

For every latent frame the scene point cloud is drawn twice with a z-buffer: once as
it is, once with the object moved. A pixel that shows the object in the moved
drawing is traced back to where the same 3D point was in the source frame.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation


@dataclass
class Correspondence:
    grid: torch.Tensor         # [T,H,W,2] source position in [-1,1] for grid_sample
    target_mask: torch.Tensor  # [T,H,W] pixels showing the moved object with a valid source
    target_full: torch.Tensor  # [T,H,W] all pixels showing the moved object
    source_mask: torch.Tensor  # [T,H,W] object in the source video


def object_transform(pts_obj, w2c0, K0, image_w, t=(0, 0, 0), axis=(0, 1, 0), angle=0.0):
    """World transform that rotates about the object centre, then translates.

    `t` is (right, up, towards the scene) in the first camera. One unit is the width
    of the view at the object's depth, so t=(0.25,0,0) moves it by a quarter frame.
    """
    centre = np.median(pts_obj, axis=0)
    depth = (w2c0 @ np.append(centre, 1.0))[2]
    unit = depth * image_w / K0[0, 0]
    axes = w2c0[:3, :3].T  # camera axes in world space
    shift = axes @ (np.array([t[0], -t[1], t[2]]) * unit)
    ax = axes @ (np.array([axis[0], -axis[1], -axis[2]], float) / np.linalg.norm(axis))
    R = Rotation.from_rotvec(ax * np.radians(angle)).as_matrix()
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = centre - R @ centre + shift
    return M


def _project(p, w2c, K):
    c = p @ w2c[:3, :3].T + w2c[:3, 3]
    z = c[:, 2]
    uv = c[:, :2] / z.clamp(min=1e-6)[:, None] * torch.stack([K[0, 0], K[1, 1]]) + K[:2, 2]
    return uv, z


def _zbuffer(uv, z, H, W, splat):
    """Index of the nearest point per pixel (-1 if none) and the depth map."""
    r = splat // 2
    offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    n = len(z)
    depth = torch.full((H * W,), float("inf"), device=z.device)
    index = torch.full((H * W,), -1, dtype=torch.long, device=z.device)
    base = torch.floor(uv).long()
    pix, ids = [], []
    for dy, dx in offs:
        x, y = base[:, 0] + dx, base[:, 1] + dy
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z > 1e-4)
        pix.append((y * W + x)[ok]); ids.append(torch.arange(n, device=z.device)[ok])
    pix, ids = torch.cat(pix), torch.cat(ids)
    depth.scatter_reduce_(0, pix, z[ids], "amin")
    win = z[ids] <= depth[pix]
    index[pix[win]] = ids[win]
    return index.view(H, W), depth.view(H, W)


@torch.no_grad()
def compute_correspondence(scene, M, H, W, device="cuda", splat=1, depth_tol=0.05):
    """scene: dict from preprocessing/reconstruct_wan.py. Output is at latent size H x W."""
    f = lambda k: torch.as_tensor(np.asarray(scene[k]), dtype=torch.float32, device=device)
    pts, w2c, K = f("pts3d"), f("w2c"), f("K").clone()
    obj_all = torch.as_tensor(scene["pts_mask"], device=device).bool()
    frame = torch.as_tensor(scene["pts_frame"], device=device)
    h0, w0 = scene["image_size"]
    K[:, 0] *= W / w0
    K[:, 1] *= H / h0
    M = torch.as_tensor(M, dtype=torch.float32, device=device)
    moved = torch.where(obj_all[:, None], pts @ M[:3, :3].T + M[:3, 3], pts)

    grids, tgt, full, src = [], [], [], []
    for t in range(len(w2c)):
        # Points of this frame only: a surface seen only in other frames has no source
        # features here, and small camera errors between frames would blur the outline.
        own = frame == t
        obj = obj_all[own]
        uv_s, z_s = _project(pts[own], w2c[t], K[t])
        uv_t, z_t = _project(moved[own], w2c[t], K[t])
        i_s, d_s = _zbuffer(uv_s, z_s, H, W, splat)
        i_t, _ = _zbuffer(uv_t, z_t, H, W, splat)
        src.append((i_s >= 0) & obj[i_s.clamp(min=0)])
        shows = (i_t >= 0) & obj[i_t.clamp(min=0)]
        ids = i_t.clamp(min=0)
        # carry the sub-pixel offset over so that a pure shift stays a pure shift
        yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
        centre = torch.stack([xx, yy], -1) + 0.5
        uv = uv_s[ids] + (centre - uv_t[ids])
        # the source pixel has to show the object, not something in front of it
        ix = uv_s[ids].floor().long()
        inside = (ix[..., 0] >= 0) & (ix[..., 0] < W) & (ix[..., 1] >= 0) & (ix[..., 1] < H)
        ds = d_s[ix[..., 1].clamp(0, H - 1), ix[..., 0].clamp(0, W - 1)]
        visible = z_s[ids] <= ds * (1 + depth_tol)
        grids.append(uv / torch.tensor([W, H], device=device) * 2 - 1)
        full.append(shows)
        tgt.append(shows & inside & visible)
    clean = lambda m: _majority(torch.stack(m).float())
    full = clean(full)
    return Correspondence(torch.stack(grids), torch.stack(tgt).float() * full, full, clean(src))


def _majority(m):
    """3x3 majority vote: closes pinholes and drops stray points."""
    return (F.avg_pool2d(m[:, None], 3, 1, 1, count_include_pad=False)[:, 0] > 0.5).float()


def convex_fill(m):
    """Fill the convex outline of the mask in every frame [T,H,W].

    A rotated object shows sides that the source video never saw. They have no 3D points,
    so the drawn mask is only part of the object.
    """
    import cv2
    out = []
    for x in m.cpu().numpy():
        y = np.zeros(x.shape, np.uint8)
        ys, xs = np.nonzero(x > 0.5)
        if len(xs):
            cv2.fillConvexPoly(y, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1)
        out.append(torch.from_numpy(np.maximum(y, x > 0.5)))
    return torch.stack(out).to(m)


def dilate(m, r):
    return m if r <= 0 else F.max_pool2d(m[:, None], 2 * r + 1, 1, r)[:, 0]


def smooth_fill(x, hole, iters=2000):
    """Replace x [C,T,H,W] inside hole [T,H,W] by a smooth blend of what surrounds it."""
    x, hole = x.float().transpose(0, 1), hole[:, None].float()
    known = 1 - hole
    mean = (x * known).sum((2, 3), keepdim=True) / known.sum((2, 3), keepdim=True).clamp(min=1)
    y = x * known + mean * hole
    for _ in range(iters):  # Laplace equation, frame borders are free
        p = F.pad(y, (1, 1, 1, 1), mode="replicate")
        avg = (p[..., 1:-1, 2:] + p[..., 1:-1, :-2] + p[..., 2:, 1:-1] + p[..., :-2, 1:-1]) / 4
        y = x * known + avg * hole
    return y.transpose(0, 1)


def warp(x, grid, mode="bilinear"):
    """Warp x [T,C,H,W] by a [T,h,w,2] grid."""
    return F.grid_sample(x.float(), grid.float(), mode=mode, padding_mode="border", align_corners=False)
