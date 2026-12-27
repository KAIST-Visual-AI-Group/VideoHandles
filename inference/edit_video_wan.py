"""Step 4 (Wan 2.2) - move or rotate the object.

    python inference/edit_video_wan.py --dir data/wan/bench --tx 0.2 --tag right

--tx/--ty/--tz are right/up/away in the first camera, in units of the frame width at
the object's depth. Writes <out_dir>/<name>_<tag>/{video.mp4, source_axes.mp4,
side_by_side.mp4, layout.jpg, meta.json}; source_axes.mp4 shows the move as 3D axes. Several edits can share one model load with --jobs, a JSON
list of objects with the same keys as the arguments.
"""
import argparse
import dataclasses
import json
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image

from videohandles_wan.backbone import NEGATIVE_PROMPT, WanBackbone
from videohandles_wan.geometry import compute_correspondence, object_transform
from videohandles_wan.visualize import draw_move, interpolate_cameras
from videohandles_wan.guidance import GuidanceConfig, edit


def layout_preview(corr, video, path):
    """First, middle and last frame: old position in red, new position in green."""
    T, H, W = corr.source_mask.shape
    rows = []
    for t in (0, T // 2, T - 1):
        up = lambda m: np.asarray(Image.fromarray((m[t].cpu().numpy() * 255).astype(np.uint8)).resize(video.shape[2:0:-1])) / 255.0
        f = video[min(4 * t, len(video) - 1)].astype(float) * 0.6
        f[..., 0] += 100 * up(corr.source_mask)
        f[..., 1] += 100 * up(corr.target_mask)
        rows.append(f.clip(0, 255).astype(np.uint8))
    Image.fromarray(np.concatenate(rows, 1)).resize((1248, 240)).save(path)


def run(bb, text, a):
    d = Path(a["dir"])
    out = Path(a["out_dir"]) / f"{d.name}_{a['tag']}"
    if (out / "video.mp4").exists() and not a["overwrite"]:
        return print("skip", out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((d / "meta.json").read_text())
    scene = dict(np.load(d / "scene.npz"))
    zs = torch.load(d / "zs.pt", map_location="cpu")
    M = object_transform(scene["pts3d"][scene["pts_mask"]], scene["w2c"][0], scene["K"][0],
                         scene["image_size"][1], (a["tx"], a["ty"], a["tz"]), a["rot_axis"], a["rot_angle"])
    corr = compute_correspondence(scene, M, *zs.shape[-2:])
    src_video = iio.imread(d / "video.mp4")
    layout_preview(corr, src_video, out / "layout.jpg")
    per_frame = corr.target_full.sum((1, 2)) / corr.source_mask.sum((1, 2)).clamp(min=1)
    print(f"{out.name}: moved object covers {per_frame.min():.0%} to {per_frame.max():.0%} of its source area")
    if per_frame.min() < 0.3 and not a["layout_only"]:
        return print("stopped: the object leaves the frame, see", out / "layout.jpg")
    w2c, K = interpolate_cameras(scene["w2c"], scene["K"], 4 * np.arange(len(scene["w2c"])))
    axes = draw_move(src_video[:len(w2c)], w2c, K, scene["pts3d"][scene["pts_mask"]], M)
    iio.imwrite(out / "source_axes.mp4", axes, fps=meta["fps"], codec="libx264", quality=9)
    if a["layout_only"]:
        return print("layout", out)

    names = {f.name for f in dataclasses.fields(GuidanceConfig)}
    cfg = GuidanceConfig(**{k: v for k, v in a.items() if k in names and v is not None})
    if a["fill_unseen"] is None:
        cfg.fill_unseen = a["rot_angle"] != 0
    if a["null_cfg"] is None:  # a real description can be followed as strongly as the text
        cfg.null_cfg = 0.0 if a["bg_prompt"] else 1.0
    t0, log = time.time(), []
    torch.cuda.reset_peak_memory_stats()
    z = edit(bb, zs, corr, text[meta["prompt"]], text[NEGATIVE_PROMPT], text[a["bg_prompt"]], cfg, meta, log)
    peak = torch.cuda.max_memory_allocated() / 2**30
    video = bb.decode(z)
    fps = meta["fps"]
    iio.imwrite(out / "video.mp4", video, fps=fps, codec="libx264", quality=9)
    n = min(len(video), len(axes))
    iio.imwrite(out / "side_by_side.mp4", np.concatenate([axes[:n], video[:n]], 2), fps=fps, codec="libx264", quality=8)
    info = dict(source=str(d), model=meta["model_path"], prompt=meta["prompt"], bg_prompt=a["bg_prompt"], source_seed=meta["seed"],
                transform={k: a[k] for k in ("tx", "ty", "tz", "rot_axis", "rot_angle")},
                guidance=dataclasses.asdict(cfg), seconds=round(time.time() - t0), peak_gpu_gb=round(peak, 1), log=log)
    (out / "meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print("saved", out, info["seconds"], "s, peak", info["peak_gpu_gb"], "GB", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir")
    p.add_argument("--jobs", help="JSON list of edits; keys override the arguments")
    p.add_argument("--out_dir", default="outputs/wan")
    p.add_argument("--tag", default="edit")
    p.add_argument("--tx", type=float, default=0.0)
    p.add_argument("--ty", type=float, default=0.0)
    p.add_argument("--tz", type=float, default=0.0)
    p.add_argument("--rot_axis", type=float, nargs=3, default=[0, 1, 0])
    p.add_argument("--rot_angle", type=float, default=0.0)
    p.add_argument("--bg_prompt", default="", help="what should appear where the object was (default: empty prompt)")
    p.add_argument("--layers", type=int, nargs="+")
    for f in ("fg_weight", "bg_weight", "lr", "null_cfg"):
        p.add_argument(f"--{f}", type=float)
    for f in ("guidance_end", "bg_local_end", "bg_blend_end", "fg_warp_end", "vacated_fill_end", "mask_dilation", "seed"):
        p.add_argument(f"--{f}", type=int)
    p.add_argument("--use_attn_map", type=int)
    p.add_argument("--null_for_orig", type=int)
    p.add_argument("--fill_unseen", type=int, help="default: on for rotations")
    p.add_argument("--grad_target_only", type=int)
    p.add_argument("--layout_only", action="store_true", help="only draw the planned layout")
    p.add_argument("--overwrite", action="store_true")
    args = vars(p.parse_args())
    jobs = json.loads(Path(args["jobs"]).read_text()) if args["jobs"] else [{}]
    jobs = [{**args, **j} for j in jobs]
    if all(j["layout_only"] for j in jobs):
        bb = text = None
    else:
        meta = json.loads((Path(jobs[0]["dir"]) / "meta.json").read_text())
        bb = WanBackbone(meta["model_path"])
        text = bb.encode_prompts(sorted({json.loads((Path(j["dir"]) / "meta.json").read_text())["prompt"] for j in jobs} | {j["bg_prompt"] for j in jobs}))
    for j in jobs:
        run(bb, text, j)
