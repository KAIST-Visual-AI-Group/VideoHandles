"""CPU test: a textured box in front of a wall, seen by a translating camera."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from videohandles_wan.geometry import compute_correspondence, object_transform, warp

H, W, h, w, f = 480, 832, 60, 104, 700.0


def render(cx, box_x, z_box=2.0, z_wall=5.0):
    """World points of a square board (centre box_x, half size .3) before a wall."""
    v, u = np.mgrid[:H:4, :W:4] + 2.0
    ray = np.stack([(u - W / 2) / f, (v - H / 2) / f, np.ones_like(u)], -1)
    p = ray * z_box + [cx, 0, 0]
    on = (abs(p[..., 0] - box_x) < .3) & (abs(p[..., 1]) < .3)
    return np.where(on[..., None], p, ray * z_wall + [cx, 0, 0]).reshape(-1, 3), on.reshape(-1)


def scene():
    cams = [0.0, 0.05, 0.1]
    P, M = zip(*[render(c, -0.5) for c in cams])
    w2c = np.tile(np.eye(4), (3, 1, 1)); w2c[:, 0, 3] = [-c for c in cams]
    K = np.tile(np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]), (3, 1, 1))
    return dict(pts3d=np.concatenate(P), pts_mask=np.concatenate(M),
                pts_frame=np.concatenate([np.full(len(m), i) for i, m in enumerate(M)]), w2c=w2c, K=K, image_size=(H, W)), cams


def test_translation():
    s, cams = scene()
    M = object_transform(s["pts3d"][s["pts_mask"]], s["w2c"][0], s["K"][0], W, (0.25, 0, 0))
    shift = 0.25 * 2.0 * W / f
    assert np.allclose(M[:3, 3], [shift, 0, 0], atol=1e-6)
    c = compute_correspondence(s, M, h, w, device="cpu")
    for t, cam in enumerate(cams):
        _, want_src = render(cam, -0.5); _, want_tgt = render(cam, -0.5 + shift)
        for got, want in ((c.source_mask[t], want_src), (c.target_mask[t], want_tgt)):
            want = torch.from_numpy(want).float().view(1, 1, H // 4, W // 4)
            want = torch.nn.functional.adaptive_avg_pool2d(want, (h, w))[0, 0] > .5
            iou = (got.bool() & want).sum() / (got.bool() | want).sum()
            assert iou > 0.85, (t, iou)
    # a quarter of the width is exactly 26 latent pixels
    xs = torch.arange(w).float().expand(3, 1, h, w)
    d = (torch.arange(w).float() - warp(xs, c.grid)[:, 0])[c.target_mask.bool()]
    assert (d - 26).abs().max() < 0.05, d


def test_identity():
    s, _ = scene()
    c = compute_correspondence(s, np.eye(4), h, w, device="cpu")
    x = torch.rand(3, 4, h, w)
    m = c.target_mask[:, None]
    assert ((warp(x, c.grid) - x) * m).abs().max() < 1e-3
    assert torch.equal(c.target_full, c.source_mask)


if __name__ == "__main__":
    test_translation(); test_identity(); print("geometry ok")
