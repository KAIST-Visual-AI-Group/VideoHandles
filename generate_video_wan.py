"""Step 1 (Wan 2.2) - generate source videos and keep the denoising trajectory.

    python generate_video_wan.py --prompt "..." --name bench --save_dir data/wan

Writes <save_dir>/<name>/{video.mp4, zs.pt, meta.json}. `zs.pt` holds the latents
[steps+1, 16, T, H, W] that the editing step needs. Several videos can be made in
one go with --prompt_file, a JSON object of the form {"name": "prompt"} or
{"name": {"prompt": "...", "seed": 1}}.
"""
import argparse
import json
import time
from pathlib import Path

import imageio.v3 as iio
import torch
from tqdm import tqdm

from videohandles_wan.backbone import (DEFAULT_MODEL, NEGATIVE_PROMPT, WanBackbone,
                                       cfg_scale, flow_sigmas)


def main(a):
    if a.prompt_file:
        jobs = json.loads(Path(a.prompt_file).read_text())
    else:
        assert a.prompt, "give --prompt or --prompt_file"
        jobs = {a.name: a.prompt}
    jobs = {k: v if isinstance(v, dict) else {"prompt": v} for k, v in jobs.items()}
    jobs = {k: v for k, v in jobs.items() if a.overwrite or not (Path(a.save_dir) / k / "zs.pt").exists()}
    if not jobs:
        return print("nothing to do")

    bb = WanBackbone(a.model_path)
    text = bb.encode_prompts([j["prompt"] for j in jobs.values()])
    sigmas = flow_sigmas(a.steps, a.shift)
    shape = (1, 16, (a.num_frames - 1) // 4 + 1, a.height // 8, a.width // 8)
    for name, job in jobs.items():
        t0, seed = time.time(), job.get("seed", a.seed)
        z = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(bb.device)
        zs = [z.half().cpu()]
        for i in tqdm(range(a.steps), desc=name):
            s, s_next = sigmas[i], sigmas[i + 1]
            vc = bb.velocity(z, s, text[job["prompt"]])
            vu = bb.velocity(z, s, text[NEGATIVE_PROMPT])
            v = vu + cfg_scale(s, bb.boundary, a.cfg_high, a.cfg_low) * (vc - vu)
            z = z + (s_next - s) * v
            zs.append(z.half().cpu())
        out = Path(a.save_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        iio.imwrite(out / "video.mp4", bb.decode(z), fps=a.fps, codec="libx264", quality=9)
        torch.save(torch.cat(zs), out / "zs.pt")
        meta = {**vars(a), "prompt": job["prompt"], "seed": seed, "seconds": round(time.time() - t0),
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        for k in ("prompt_file", "name", "overwrite", "save_dir"):
            meta.pop(k)
        (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print("saved", out, meta["seconds"], "s, peak", meta["peak_gpu_gb"], "GB", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prompt")
    p.add_argument("--name", default="sample_0000")
    p.add_argument("--prompt_file")
    p.add_argument("--save_dir", default="data/wan")
    p.add_argument("--model_path", default=DEFAULT_MODEL)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=81)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--shift", type=float, default=12.0)
    p.add_argument("--cfg_high", type=float, default=4.0, help="CFG scale of the high-noise expert")
    p.add_argument("--cfg_low", type=float, default=3.0, help="CFG scale of the low-noise expert")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    main(p.parse_args())
