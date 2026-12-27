"""CPU test with a tiny random Wan transformer: feature capture, gradients, full loop."""
import sys
from pathlib import Path

import torch
from diffusers import WanTransformer3DModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from videohandles_wan.backbone import RecordingProcessor, WanBackbone, flow_sigmas
from videohandles_wan.geometry import Correspondence
from videohandles_wan.guidance import GuidanceConfig, edit


def tiny():
    torch.manual_seed(0)
    bb = WanBackbone.__new__(WanBackbone)
    bb.device, bb.dtype, bb.boundary, bb.feats, bb.active = "cpu", torch.float32, 0.0, {}, "transformer"
    m = WanTransformer3DModel(num_attention_heads=2, attention_head_dim=24, text_dim=16, ffn_dim=64, num_layers=4).eval()
    m.requires_grad_(False)
    for i, b in enumerate(m.blocks):
        b.attn1.set_processor(RecordingProcessor(i, bb.feats))
    bb.experts = {"transformer": m}
    return bb, m


def test_features_and_gradient():
    bb, m = tiny()
    z, text = torch.randn(1, 16, 3, 8, 12), torch.randn(1, 5, 16)
    seen = {}
    hook = m.blocks[2].attn1.to_v.register_forward_hook(lambda _m, _i, o: seen.update(v=o))
    m(z, torch.tensor([700.0]), text)
    hook.remove()
    f = bb.features(z, 0.7, text, [1, 2])
    assert set(f) == {f"{k}_{l}" for k in ("query", "key", "value") for l in (1, 2)}
    assert torch.allclose(f["value_2"].reshape(1, -1, 48), seen["v"], atol=1e-5)

    def loss(x):
        return sum(v.pow(2).mean() for v in bb.features(x, 0.7, text, [1, 2], grad=True).values())
    x = z.clone().requires_grad_(True)
    g = torch.autograd.grad(loss(x), x)[0]
    e = torch.zeros_like(z); e[0, 3, 1, 4, 5] = 1e-2
    with torch.no_grad():
        num = (loss(z + e) - loss(z - e)) / 2e-2
    assert abs(num - g[0, 3, 1, 4, 5]) < 0.05 * g.abs().max(), (num, g[0, 3, 1, 4, 5])


def test_loop():
    bb, _ = tiny()
    T, H, W, steps = 3, 8, 12, 6
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    grid = torch.stack([(x + .5) / W * 2 - 1, (y + .5) / H * 2 - 1], -1).float().expand(T, H, W, 2)
    m = torch.zeros(T, H, W); m[:, 2:6, 4:8] = 1
    src, text = torch.randn(steps + 1, 16, T, H, W), torch.randn(1, 5, 16)
    log = []
    cfg = GuidanceConfig(layers=[1, 2], guidance_end=4, bg_local_end=2, bg_blend_end=steps, fg_warp_end=1, mask_dilation=0)
    out = edit(bb, src, Correspondence(grid, m, m, m), text, text, text, cfg, dict(shift=5.0, cfg_high=4.0, cfg_low=3.0), log)
    assert out.isfinite().all() and len(log) == 4
    assert torch.allclose(out[0] * (1 - m), src[-1] * (1 - m))  # background is kept exactly


if __name__ == "__main__":
    test_features_and_gradient(); test_loop(); print("guidance ok")
