"""Wan 2.2 T2V-A14B backbone for VideoHandles.

Uses the stock `diffusers` weights and modules, so nothing has to be patched.
Wan runs one self-attention over all space-time tokens. We record its query, key
(both before rotary embedding, so they do not encode position) and value.

Wan 2.2 A14B has two experts: `transformer` handles the noisy steps
(sigma >= boundary_ratio) and `transformer_2` the remaining ones. Only the expert
in use is kept on the GPU.
"""
import gc
from typing import Dict, List, Optional

import torch
from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
from diffusers.models.transformers.transformer_wan import WanAttnProcessor
from torch.utils.checkpoint import checkpoint

# The memory-efficient float32 kernel was measured to be inaccurate on some RTX PRO 6000
# (Blackwell) setups with torch 2.7.1. bf16 attention uses the flash kernel and is unaffected.
torch.backends.cuda.enable_mem_efficient_sdp(False)

DEFAULT_MODEL = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"

# Negative prompt shipped with the official Wan repository.
NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


class RecordingProcessor(WanAttnProcessor):
    """Wan self-attention processor that can also hand out Q, K and V."""

    def __init__(self, layer: int, store: Dict[str, torch.Tensor]):
        super().__init__()
        self.layer, self.store, self.on = layer, store, False

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, rotary_emb=None):
        if self.on:
            # Projections are cheap next to attention, so compute them again here
            # and leave the attention itself to diffusers.
            self.store[f"query_{self.layer}"] = attn.norm_q(attn.to_q(hidden_states))
            self.store[f"key_{self.layer}"] = attn.norm_k(attn.to_k(hidden_states))
            self.store[f"value_{self.layer}"] = attn.to_v(hidden_states)
        return super().__call__(attn, hidden_states, encoder_hidden_states,
                                attention_mask, rotary_emb)


class WanBackbone:
    def __init__(self, model_path=DEFAULT_MODEL, device="cuda", dtype=torch.bfloat16):
        self.model_path, self.device, self.dtype = model_path, device, dtype
        # Wan 2.1 has a single transformer and no boundary.
        self.boundary = WanPipeline.load_config(model_path).get("boundary_ratio") or 0.0
        self.vae = AutoencoderKLWan.from_pretrained(
            model_path, subfolder="vae", torch_dtype=torch.float32).eval()
        self.vae.requires_grad_(False)
        self.experts, self.feats = {}, {}
        self.active: Optional[str] = None

    # -- text -----------------------------------------------------------------
    @torch.no_grad()
    def encode_prompts(self, prompts: List[str]) -> Dict[str, torch.Tensor]:
        """Encode prompts (the negative prompt is always added), then free T5."""
        pipe = WanPipeline.from_pretrained(
            self.model_path, transformer=None, transformer_2=None, vae=None,
            torch_dtype=self.dtype).to(self.device)
        out = {}
        for p in [NEGATIVE_PROMPT, *prompts]:
            e, _ = pipe.encode_prompt(p, do_classifier_free_guidance=False,
                                      max_sequence_length=512, device=self.device)
            out[p] = e.to(self.dtype)
        del pipe
        gc.collect(); torch.cuda.empty_cache()
        return out

    # -- transformer ----------------------------------------------------------
    def _expert(self, sigma: float) -> WanTransformer3DModel:
        name = "transformer" if sigma >= self.boundary else "transformer_2"
        if name not in self.experts:
            m = WanTransformer3DModel.from_pretrained(
                self.model_path, subfolder=name, torch_dtype=self.dtype).eval()
            m.requires_grad_(False)
            for i, b in enumerate(m.blocks):
                b.attn1.set_processor(RecordingProcessor(i, self.feats))
            self.experts[name] = m
        if self.active != name:
            if self.active is not None:
                self.experts[self.active].to("cpu")
                torch.cuda.empty_cache()
            self.experts[name].to(self.device)
            self.active = name
        return self.experts[name]

    def _prepare(self, m, z, sigma, text):
        rotary = m.rope(z)
        h = m.patch_embedding(z.to(self.dtype)).flatten(2).transpose(1, 2)
        t = torch.full((z.shape[0],), sigma * 1000.0, device=z.device)
        temb, tproj, ctx, _ = m.condition_embedder(t, text, None)
        return h, temb, tproj.unflatten(1, (6, -1)), ctx, rotary

    @torch.no_grad()
    def velocity(self, z, sigma, text):
        """Flow-matching velocity (noise - data) for one text condition."""
        m = self._expert(sigma)
        self._record(m, [])
        t = torch.full((z.shape[0],), sigma * 1000.0, device=z.device)
        return m(z.to(self.dtype), t, text, return_dict=False)[0].float()

    def _record(self, m, layers):
        self.feats.clear()
        for i, b in enumerate(m.blocks):
            b.attn1.processor.on = i in layers

    def features(self, z, sigma, text, layers: List[int], grad=False):
        """Q/K/V of `layers`, each [T, H/2, W/2, C]. Later blocks are not run."""
        m = self._expert(sigma)
        # Recording stays on after this call: checkpointing re-runs the blocks during
        # backward and has to see exactly the same operations.
        self._record(m, layers)
        with torch.set_grad_enabled(grad):
            h, _, tproj, ctx, rotary = self._prepare(m, z, sigma, text)
            for i in range(max(layers) + 1):
                if grad:
                    h = checkpoint(m.blocks[i], h, ctx, tproj, rotary, use_reentrant=False)
                else:
                    h = m.blocks[i](h, ctx, tproj, rotary)
        T, H, W = z.shape[2], z.shape[3] // 2, z.shape[4] // 2
        out = {k: v[0].reshape(T, H, W, -1) for k, v in self.feats.items()}
        self.feats.clear()
        return out

    # -- vae ------------------------------------------------------------------
    @torch.no_grad()
    def decode(self, z):
        """Latents [1,16,T,H,W] -> uint8 frames [F,H,W,3]."""
        if self.active is not None:  # make room on the GPU
            self.experts[self.active].to("cpu"); self.active = None
            torch.cuda.empty_cache()
        c, vae = self.vae.config, self.vae.to(self.device)
        mean = torch.tensor(c.latents_mean).view(1, -1, 1, 1, 1).to(self.device)
        std = torch.tensor(c.latents_std).view(1, -1, 1, 1, 1).to(self.device)
        x = vae.decode(z.to(self.device).float() * std + mean, return_dict=False)[0]
        self.vae.to("cpu"); torch.cuda.empty_cache()
        return ((x[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()


def flow_sigmas(steps: int, shift: float) -> List[float]:
    s = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    return (shift * s / (1 + (shift - 1) * s)).tolist()


def cfg_scale(sigma, boundary, high, low):
    return high if sigma >= boundary else low
