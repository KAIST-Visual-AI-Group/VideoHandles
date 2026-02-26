"""Generate a source video using Open-Sora and save the full latent trajectory.

The latent trajectory (zs.pt) stores [z_T, z_{T-1}, ..., z_0] and is required
by the VideoHandles editing step (inference/edit_video.py).

Usage:
    python generate_video.py --prompt "A person playing pool" --save_dir ./data/output_videos

Output layout (inside --save_dir):
    sample_0000/
    ├── video.mp4   – decoded video
    └── zs.pt       – latent trajectory, shape [num_steps+1, C, F, H, W]
"""
import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from opensora.datasets.aspect import get_image_size, get_num_frames
from opensora.datasets.utils import save_sample
from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.schedulers.rf.rectified_flow import timestep_transform
from opensora.utils.config_utils import read_config
from opensora.utils.inference_utils import (
    append_score_to_prompts,
    collect_references_batch,
    extract_json_from_prompts,
    prepare_multi_resolution_info,
)
from opensora.utils.misc import to_torch_dtype


def main(args):
    device = f"cuda:{args.device}"

    cfg = read_config(args.cfg_path)
    if args.dit_path:
        cfg.model.from_pretrained = args.dit_path
    if args.vae_path:
        cfg.vae.from_pretrained = args.vae_path

    dtype = to_torch_dtype(cfg.get("dtype", "bf16"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg.resolution = args.resolution
    cfg.aspect_ratio = args.aspect_ratio
    cfg.num_frames = args.num_frames

    multi_resolution = cfg.get("multi_resolution", None)
    fps = cfg.fps
    save_fps = cfg.get("save_fps", fps // cfg.get("frame_interval", 1))

    image_size = get_image_size(cfg.resolution, cfg.aspect_ratio)
    num_frames = get_num_frames(cfg.num_frames)
    input_size = (num_frames, *image_size)

    # ── Build models ──────────────────────────────────────────────────────────
    text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
    vae = build_module(cfg.vae, MODELS).to(device, dtype).eval()
    latent_size = vae.get_latent_size(input_size)

    model = (
        build_module(
            cfg.model,
            MODELS,
            input_size=latent_size,
            in_channels=vae.out_channels,
            caption_channels=text_encoder.output_dim,
            model_max_length=text_encoder.model_max_length,
        )
        .to(device, dtype)
        .eval()
    )

    scheduler = build_module(cfg.scheduler, SCHEDULERS)
    text_encoder.y_embedder = model.y_embedder

    for m in [text_encoder.t5.model, vae, model]:
        for p in m.parameters():
            p.requires_grad_(False)

    # ── Encode text ───────────────────────────────────────────────────────────
    prompts = [args.prompt]
    refs, ms = [""], [""]
    prompts, refs, ms = extract_json_from_prompts(prompts, refs, ms)
    prompts = append_score_to_prompts(prompts, args.aes, args.flow, None)
    refs = collect_references_batch(refs, vae, image_size)

    model_args = prepare_multi_resolution_info(
        multi_resolution, len(prompts), image_size, num_frames, fps, device, dtype
    )

    with torch.no_grad():
        n = len(prompts)
        text_args = text_encoder.encode(prompts)
        null_f = text_encoder.null(n)
        text_args["y"] = torch.cat([text_args["y"], null_f], 0)
    model_args.update(text_args)

    cfg_scale = scheduler.cfg_scale

    # ── Initial noise (z_T) ───────────────────────────────────────────────────
    generator = torch.Generator(device=device).manual_seed(args.seed)
    z = torch.randn(1, vae.out_channels, *latent_size, device=device, dtype=dtype, generator=generator)

    # ── Build timestep schedule (same as guided_denoising_from_traj) ─────────
    timesteps = [
        (1.0 - i / scheduler.num_sampling_steps) * scheduler.num_timesteps
        for i in range(scheduler.num_sampling_steps)
    ]
    if scheduler.use_discrete_timesteps:
        timesteps = [int(round(t)) for t in timesteps]
    timesteps = [torch.tensor([t] * z.shape[0], device=device) for t in timesteps]
    if scheduler.use_timestep_transform:
        timesteps = [
            timestep_transform(t, model_args, num_timesteps=scheduler.num_timesteps)
            for t in timesteps
        ]

    # ── Denoising loop – collect full trajectory ──────────────────────────────
    # zs[0] = z_T, zs[-1] = z_0  (matches the indexing in guided_denoising_from_traj)
    zs = [z.cpu().clone()]

    with torch.no_grad():
        for i, t in enumerate(tqdm(timesteps, desc="Generating")):
            ti = timesteps[i][:, None, None, None, None] / scheduler.num_timesteps
            ti_1 = (
                timesteps[i + 1][:, None, None, None, None] / scheduler.num_timesteps
                if i < len(timesteps) - 1
                else 0
            )

            z_in = torch.cat([z, z], 0)
            t_in = torch.cat([t, t], 0)
            pred = model(z_in, t_in, **model_args).chunk(2, dim=1)[0]
            pred_cond, pred_uncond = pred.chunk(2, dim=0)
            v_pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)

            z0_pred = z + v_pred * ti
            z = (z0_pred - v_pred * ti_1).detach()
            zs.append(z.cpu().clone())

    # ── Decode and save video ─────────────────────────────────────────────────
    z0 = zs[-1].to(device, dtype)
    with torch.no_grad():
        x0 = vae.decode(z0, num_frames=num_frames)

    sample_dir = Path(args.save_dir) / "sample_0000"
    sample_dir.mkdir(parents=True, exist_ok=True)

    save_sample(
        x0[0],
        fps=save_fps,
        save_path=str(sample_dir / "video"),
        save_image_together=True,
    )

    # ── Save latent trajectory ────────────────────────────────────────────────
    # Shape: [num_steps+1, C, F, H, W]  (batch-dim squeezed, B=1)
    zs_tensor = torch.cat(zs, dim=0)  # each zs[i]: [1,C,F,H,W] → cat → [N,C,F,H,W]
    torch.save(zs_tensor, sample_dir / "zs.pt")

    print(f"[✓] Video   saved to: {sample_dir}/video.mp4")
    print(f"[✓] Latents saved to: {sample_dir}/zs.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a video and save the latent trajectory.")
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--cfg_path", default="configs/inference/sample.py")
    parser.add_argument("--dit_path", type=str, default=None)
    parser.add_argument("--vae_path", type=str, default=None)
    parser.add_argument("--resolution", default="240p")
    parser.add_argument("--aspect_ratio", default="1:1")
    parser.add_argument("--num_frames", default="2s")
    parser.add_argument("--aes", type=float, default=15)
    parser.add_argument("--flow", type=float, default=2)
    parser.add_argument("--seed", type=int, default=63)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./data/output_videos")
    args = parser.parse_args()
    main(args)
