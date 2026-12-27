"""VideoHandles guided denoising with Wan 2.2.

The algorithm is the one of the paper: features of the source video are moved along
3D correspondences and the edited latent is optimised so that its features match them
(foreground), while the rest keeps the source features (background). Differences from
the paper's setup, needed because Wan attends over space and time jointly:
  * Q/K/V come from a few joint attention blocks instead of separate spatial blocks;
  * the gradient is normalised, so step sizes are in units of the latent's std;
  * the network is run only up to the last guided block for the losses.
"""
from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .backbone import NEGATIVE_PROMPT, cfg_scale, flow_sigmas
from .geometry import Correspondence, convex_fill, dilate, smooth_fill, warp


@dataclass
class GuidanceConfig:
    layers: List[int] = field(default_factory=lambda: [8, 12, 16, 20])
    fg_weight: float = 1.0
    bg_weight: float = 0.5
    lr: float = 0.05             # latent update per step (RMS inside the updated region)
    grad_target_only: bool = True  # update only around the moved object, not where it was
    guidance_end: int = 25       # guide steps [0, guidance_end)
    bg_local_end: int = 15       # later the background loss compares averages only
    bg_blend_end: int = 20       # copy the source latent outside the edited region
    fg_warp_end: int = 3         # copy the warped source latent into the target region
    mask_dilation: int = 2       # latent pixels added around the edited region
    fill_unseen: bool = False    # let the model paint inside the convex outline (for rotations)
    use_attn_map: bool = True    # weight the update by attention to the moved object
    null_for_orig: bool = True   # empty prompt where the object used to be
    null_cfg: float = 1.0        # guidance scale for that empty prompt, 0 = same as the text
    vacated_fill_end: int = 15   # until then, start the vacated spot from its surroundings (0 = plain noise)
    seed: int = 0


def _down(m):  # latent mask -> token mask
    return (F.avg_pool2d(m[:, None], 2)[:, 0] >= 0.5).float()


def _attn_map(feats, layers, mask):
    """Mean affinity of each token to the moved object in its frame, in [0,1]."""
    maps = []
    T, H, W, _ = feats[f"query_{layers[0]}"].shape
    m = mask.reshape(T, -1, 1)
    for l in layers:
        q = feats[f"query_{l}"].detach().float().reshape(T, H * W, -1)
        k = feats[f"key_{l}"].detach().float().reshape(T, H * W, -1)
        obj_q = (q * m).sum(1) / m.sum(1).clamp(min=1)
        maps.append(torch.einsum("tc,tnc->tn", obj_q, k))
    a = torch.stack([(x - x.mean()) / x.std() for x in maps]).mean(0).reshape(T, H, W)
    lo, hi = a.amin((1, 2), keepdim=True), a.amax((1, 2), keepdim=True)
    return (a - lo) / (hi - lo + 1e-6)


@torch.no_grad()
def edit(bb, src_zs, corr: Correspondence, text, text_neg, text_null, cfg: GuidanceConfig, meta, log=None):
    """src_zs: [steps+1,16,T,H,W] from generate_video_wan.py. Returns the edited latent."""
    dev = bb.device
    src_zs = src_zs.float()
    steps = len(src_zs) - 1
    sigmas = flow_sigmas(steps, meta["shift"])

    tgt, full, src = corr.target_mask, corr.target_full, corr.source_mask
    if cfg.fill_unseen:
        full = convex_fill(full)
    region = ((dilate(src, cfg.mask_dilation) + dilate(full, cfg.mask_dilation)) > 0).float()
    vacated = dilate(src, cfg.mask_dilation) * (1 - full)
    grad5 = (dilate(full, cfg.mask_dilation) if cfg.grad_target_only else region)[None, None]
    region5, tgt5, full5, vac5 = (m[None, None] for m in (region, tgt, full, vacated))
    tgt_tok, bg_tok = _down(tgt), 1 - _down(region)
    grid_tok = F.interpolate(corr.grid.permute(0, 3, 1, 2), scale_factor=0.5, mode="area").permute(0, 2, 3, 1)

    z = src_zs[0][None].to(dev)
    noise = torch.randn(z.shape, generator=torch.Generator().manual_seed(cfg.seed)).to(dev)
    z = z * (1 - region5) + noise * region5

    # The layout is decided at high noise. Plain noise there often grows an unrelated object,
    # so the vacated spot follows the noised surroundings of the clean source first.
    hole = dilate(src, cfg.mask_dilation)
    filled = smooth_fill(src_zs[-1].to(dev), hole)[None] if cfg.vacated_fill_end else None

    bar = tqdm(range(steps), desc="edit")
    for i in bar:
        s, s_next = sigmas[i], sigmas[i + 1]
        src_z = src_zs[i][None].to(dev)
        if i < cfg.fg_warp_end:
            moved = warp(src_z[0].transpose(0, 1), corr.grid, "nearest").transpose(0, 1)[None]
            z = z * (1 - tgt5) + moved * tgt5

        if i < cfg.vacated_fill_end:
            z = z * (1 - vac5) + ((1 - s) * filled + s * noise) * vac5

        if i < cfg.guidance_end:
            ref = bb.features(src_z, s, text, cfg.layers)
            z = z.detach().requires_grad_(True)
            with torch.enable_grad():
                cur = bb.features(z, s, text, cfg.layers, grad=True)
                fg = bg = 0.0
                for k, f in cur.items():
                    f, r = f.float(), ref[k].float()
                    scale = r.abs().mean()
                    r_moved = warp(r.permute(0, 3, 1, 2), grid_tok).permute(0, 2, 3, 1)
                    fg = fg + ((f - r_moved).abs().mean(-1) * tgt_tok).sum() / tgt_tok.sum().clamp(min=1) / scale
                    if i < cfg.bg_local_end:
                        b = ((f - r).abs().mean(-1) * bg_tok).sum() / bg_tok.sum()
                    else:
                        w = bg_tok[..., None] / bg_tok.sum()
                        b = ((f - r) * w).sum((0, 1, 2)).abs().mean()
                    bg = bg + b / scale
                fg, bg = fg / len(cur), bg / len(cur)
                g = torch.autograd.grad(cfg.fg_weight * fg + cfg.bg_weight * bg, z)[0]
            if cfg.use_attn_map:
                a = F.interpolate(_attn_map(cur, cfg.layers, tgt_tok)[:, None], scale_factor=2, mode="bilinear")
                g = g * a[:, 0][None, None]
            g = g * grad5
            rms = (g.pow(2).sum() / (grad5.sum() * g.shape[1])).sqrt()
            step = (g / (rms + 1e-12) * cfg.lr).clamp(-4 * cfg.lr, 4 * cfg.lr)
            z = z.detach() - step
            bar.set_postfix(fg=f"{fg.item():.3f}", bg=f"{bg.item():.3f}")
            if log is not None:
                log.append(dict(step=i, sigma=s, fg=fg.item(), bg=bg.item()))
            del cur, ref, g

        vc, vu = bb.velocity(z, s, text), bb.velocity(z, s, text_neg)
        w = cfg_scale(s, bb.boundary, meta["cfg_high"], meta["cfg_low"])
        v = vu + w * (vc - vu)
        if cfg.null_for_orig:
            # Not `vu`: Wan's negative prompt describes defects such as overexposure.
            vn = bb.velocity(z, s, text_null)
            v = v * (1 - vac5) + (vu + (cfg.null_cfg or w) * (vn - vu)) * vac5
        z = z + (s_next - s) * v
        if i < cfg.bg_blend_end:
            z = z * region5 + src_zs[i + 1][None].to(dev) * (1 - region5)
    return z
