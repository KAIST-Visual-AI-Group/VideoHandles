import argparse
import warnings
from scipy.spatial.transform import Rotation
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from videohandles.denoising_functions import (
    compute_3d_correspondence_mp,
    compute_3d_correspondence_v1,
    compute_3d_correspondence_mp_v2,
    convert_tf_to_global,
    get_broadcasted_idx_tuple_v2,
    guided_denoising_from_traj,
    enlarge_mask,
)
from PIL import Image, ImageFilter

from jutils import imageutil, sysutil
from opensora.datasets import save_sample
from opensora.datasets.aspect import get_image_size, get_num_frames
from opensora.datasets.utils import read_video_from_path
from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.config_utils import read_config
from opensora.utils.inference_utils import (
    append_score_to_prompts,
    collect_references_batch,
    extract_json_from_prompts,
    load_prompts,
    prepare_multi_resolution_info,
)
from opensora.acceleration.checkpoint import set_grad_checkpoint
from opensora.utils.misc import to_torch_dtype


def load_prompts(prompt_path):
    with open(prompt_path) as f:
        lines = [line.rstrip() for line in f]
    return lines


def main(args):
    device = f"cuda:{args.device}"
    cfg = read_config(args.cfg_path)
    cfg.model.from_pretrained = args.dit_path
    cfg.vae.from_pretrained = args.vae_path

    dtype = to_torch_dtype(cfg.get("dtype", "bf16"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    guidance_type = args.guidance_type
    if guidance_type == "feature":
        guidance_type_name = "_".join(sorted(args.feature_type))
        

    config_dirname = f"s={args.feature_block_start_idx}-e={args.feature_block_end_idx}-lr={args.lr}-bg_lr={args.bg_lr}-bg_end={args.bg_masking_end}-fg_ps={args.fg_patch_size}-bg_ps={args.bg_patch_size}-bg_ltype={args.bg_loss_type[0]}-nul={args.use_null_for_orig}-fg_attn={args.use_fg_attn_map}-bg_sched={args.bg_scheduling}-occl_aware={args.occlusion_aware}-use_t={args.use_temporal}"
    if "warped" in guidance_type:
        config_dirname = f"{guidance_type}-"+config_dirname
    assert args.tag is not None
    sub_dirname = os.path.join(config_dirname, args.tag)

    example_dir = Path(os.path.join(args.output_top_dir, sub_dirname))
    example_dir.mkdir(exist_ok=True, parents=True)

    args_dic = vars(args)
    sysutil.save_config(example_dir / "config.yaml", args_dic)

    src_zts = torch.load(args.src_zts_path).to("cpu", dtype)
    src_feats_list = None
    latent_F, latent_H, latent_W = src_zts.shape[-3:]

    """ Prepare 3D masks """
    pts_data_path = args.src_zts_path.replace("zs.pt", "3d_mask.pkl")
    if not os.path.exists(pts_data_path):
        pts_data_path = pts_data_path.replace("3d_mask.pkl", "3d_mask-swin-3.pkl")
    assert Path(pts_data_path).exists(), f"{pts_data_path} not exists"
    with open(pts_data_path, "rb") as f:
        pts_data = pickle.load(f)

    pts = pts_data["pts3d"]
    pts_mask = pts_data["pts_mask"]
    extrinsics = pts_data["extrinsics"]
    intrinsics = pts_data["intrinsics"]
    image_h, image_w = pts_data["output_size"]
    # pts_col = pts_data["col"]
    
    tf_cam = np.eye(4)
    # translation
    tf_cam[0, -1] = args.tx
    tf_cam[1, -1] = args.ty
    tf_cam[2, -1] = args.tz

    # rotation
    rot_axis = np.array(args.rot_axis)
    rot_axis = rot_axis / np.linalg.norm(rot_axis)
    rot_angle = np.radians(args.rot_angle) # degrees to radians (180 -> np.pi)
    rot = Rotation.from_rotvec(rot_axis * rot_angle)
    R = rot.as_matrix()
    tf_cam[:3,:3] = R

    tf_global = convert_tf_to_global(pts, extrinsics[0], tf_cam, True)

    tmp_dir = Path(os.path.dirname(args.src_zts_path))
    if args.pc_mask_method == "bbox":
        mask_dir_path = list(tmp_dir.glob("masks-*"))[0]
    elif "sam" in args.pc_mask_method:
        mask_dir_path = list(tmp_dir.glob("sam-masks-*"))[0]
    args.mask_dir_path = mask_dir_path
    print(f"mask_dir_path found at {args.mask_dir_path}")

    mdp = args.mask_dir_path
    mask_paths = imageutil.dir2images(mdp)
    mask_paths = sorted(mask_paths)
    first_frame_2d_mask_path = mask_paths[0]
    mask2d_img = Image.open(first_frame_2d_mask_path)

    pc_mask_data_path = f"{args.pc_mask_method}"
    if "max_filter" in args.pc_mask_method:
        mask2d_img = enlarge_mask(
            mask2d_img, args.max_filter_kernel_size, args.max_filter_iter
        )
        pc_mask_data_path += f"-k={args.max_filter_kernel_size}-i={args.max_filter_iter}"
    pc_mask_data_path += f"-txyz={args.tx}_{args.ty}_{args.tz}-axis={rot_axis[0]:.1f}_{rot_axis[1]:.1f}_{rot_axis[2]:.1f}-ang={args.rot_angle}-occl_aware={args.occlusion_aware}"

    mask2d_img.save(example_dir / f"mask2d_img.png")

    pc_mask_data_path = Path(
        args.src_zts_path.replace("zs.pt", f"{pc_mask_data_path}.pkl")
    )
    num_frames = get_num_frames(cfg.num_frames)

    latent_obj_mask_trans = None
    orig_idx_selected, new_idx_selected, latent_obj_mask, latent_obj_mask_trans = (
        compute_3d_correspondence_mp_v2(
            pts,
            pts_mask,
            image_h,
            image_w,
            num_frames,
            latent_H,
            latent_W,
            latent_F,
            extrinsics,
            intrinsics,
            tf_global,
            mask2d_img,
            args.occlusion_aware,
        )
    )

    try:
        orig_mask_vis = [Image.fromarray((x.cpu().float().numpy()*255).astype(np.uint8)).resize((320,320), Image.NEAREST) for x in latent_obj_mask[0,0]]
        imageutil.images2mp4(orig_mask_vis, str(example_dir / f"latent_obj_mask.mp4"))
        trans_mask_vis = [Image.fromarray((x.cpu().float().numpy()*255).astype(np.uint8)).resize((320,320), Image.NEAREST) for x in latent_obj_mask_trans[0,0]]
        imageutil.images2mp4(trans_mask_vis, str(example_dir / f"latent_obj_mask_trans.mp4"))
    except Exception as e:
        print(e)

    num_corres = len(orig_idx_selected[-1])
    print("# corres:", num_corres)

    orig_idx_selected = get_broadcasted_idx_tuple_v2(
        orig_idx_selected, 5  # [b,c,t,h,w]
    )
    new_idx_selected = get_broadcasted_idx_tuple_v2(
        new_idx_selected, 5
    )

    """
    build text_encoder and vae
    """
    text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
    vae = build_module(cfg.vae, MODELS).to(device, dtype).eval()

    cfg.resolution = args.resolution
    cfg.aspect_ratio = args.aspect_ratio
    cfg.num_frames = args.num_frames

    multi_resolution = cfg.get("multi_resolution", None)
    fps = cfg.fps
    save_fps = cfg.get("save_fps", fps // cfg.get("frame_interval", 1))

    image_size = get_image_size(cfg.resolution, cfg.aspect_ratio)
    num_frames = get_num_frames(cfg.num_frames)
    input_size = (num_frames, *image_size)
    latent_size = vae.get_latent_size(input_size)
    latent_F, latent_H, latent_W = latent_size

    """
    build diffusion model
    """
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

    if args.gradient_checkpointing:
        set_grad_checkpoint(model)

    if args.prompt is None:
        prompts = load_prompts(args.prompt_path)
    else:
        prompts = [args.prompt]

    generator = torch.Generator(device=device).manual_seed(args.seed)

    if args.start_from_same_zT:
        zT = src_zts[0][None].to(device, dtype)
    else:
        zT = torch.randn(
            len(prompts),
            vae.out_channels,
            *latent_size,
            device=device,
            dtype=dtype,
            generator=generator,
        )
    refs = [""]
    ms = [""]

    prompts, refs, ms = extract_json_from_prompts(prompts, refs, ms)
    prompts = append_score_to_prompts(prompts, args.aes, args.flow, args.camera_motion)
    refs = collect_references_batch(refs, vae, image_size)

    model_args = prepare_multi_resolution_info(
        multi_resolution, len(prompts), image_size, num_frames, fps, device, dtype
    )
    # compute text feature and free text_encoder
    with torch.no_grad():
        n = len(prompts)
        text_args = text_encoder.encode(prompts)
        null_f = text_encoder.null(n)
        text_args["y"] = torch.cat([text_args["y"], null_f], 0)

    model_args.update(text_args)
    del text_encoder
    sysutil.clean_gpu()

    fg_loss_feat_keys = []
    if args.use_temporal:
        for i in range(0, 28, 2):
            fg_loss_feat_keys.append(f"spatial_block_query_{i}")
            fg_loss_feat_keys.append(f"spatial_block_key_{i}")
            fg_loss_feat_keys.append(f"spatial_block_value_{i}")
            fg_loss_feat_keys.append(f"temporal_block_query_{i}")
            fg_loss_feat_keys.append(f"temporal_block_key_{i}")
            fg_loss_feat_keys.append(f"temporal_block_value_{i}")
    else:
        for i in range(args.fg_block_start_idx, args.fg_block_end_idx, args.fg_block_interval):
            if "query" in args.feature_type:
                fg_loss_feat_keys.append(f"spatial_block_query_{i}")
            if "key" in args.feature_type:
                fg_loss_feat_keys.append(f"spatial_block_key_{i}")
            if "value" in args.feature_type:
                fg_loss_feat_keys.append(f"spatial_block_value_{i}")
    
    bg_loss_feat_keys = []
    if args.use_temporal:
        for i in range(args.feature_block_start_idx,args.feature_block_end_idx,args.feature_block_interval*2):
            bg_loss_feat_keys.append(f"spatial_block_query_{i}")
            bg_loss_feat_keys.append(f"spatial_block_key_{i}")
            bg_loss_feat_keys.append(f"spatial_block_value_{i}")
            bg_loss_feat_keys.append(f"temporal_block_query_{i}")
            bg_loss_feat_keys.append(f"temporal_block_key_{i}")
            bg_loss_feat_keys.append(f"temporal_block_value_{i}")
    else:
        for i in range(
            args.feature_block_start_idx,
            args.feature_block_end_idx,
            args.feature_block_interval,
        ):
            if "feature" in args.feature_type:
                bg_loss_feat_keys.append(f"spatial_block_{i}")
            if "query" in args.feature_type:
                bg_loss_feat_keys.append(f"spatial_block_query_{i}")
            if "key" in args.feature_type:
                bg_loss_feat_keys.append(f"spatial_block_key_{i}")
            if "value" in args.feature_type:
                bg_loss_feat_keys.append(f"spatial_block_value_{i}")



    if args.orig_obj_random_init:
        print("[!] For the original object area, fill with random noise")
        generator = torch.Generator(device=device).manual_seed(args.seed)
        rnd_zT = (
            torch.randn(*zT.shape, device=device, dtype=dtype, generator=generator)
            / args.orig_obj_var_denominator
        )
        # zT[orig_idx_selected] = rnd_zT[orig_idx_selected] # old version
        latent_obj_mask = latent_obj_mask.to(zT)
        zT = zT * (1 - latent_obj_mask) + rnd_zT * latent_obj_mask # updated

    traj = guided_denoising_from_traj(
        model,
        vae,
        scheduler,
        z=zT,
        orig_idx_selected=orig_idx_selected,
        new_idx_selected=new_idx_selected,
        latent_mask=latent_obj_mask,
        mask_trans=latent_obj_mask_trans,
        src_zts=src_zts,
        prompts=prompts,
        model_args=model_args,
        device=device,
        progress=True,
        return_traj=True,
        use_cfg2=False,
        save_intermediate=True,
        save_interval=args.save_interval,
        save_path=example_dir,
        num_frames=num_frames,
        fps=save_fps,
        num_opt_iter=args.num_opt_iter,
        lr=args.lr,
        bg_lr=args.bg_lr,
        corres_end_frame=None,
        fg_masking_end=args.fg_masking_end,
        bg_masking_end=args.bg_masking_end,
        weight_scheduling=args.weight_scheduling,
        guidance_type=guidance_type,
        fg_loss_feat_keys=fg_loss_feat_keys,
        bg_loss_feat_keys=bg_loss_feat_keys,
        src_feats_list=src_feats_list,
        sequential_update=args.sequential_update,
        use_src_z0_only=args.use_src_z0_only,
        fg_spt_weight=args.fg_spt_weight,
        bg_spt_weight=args.bg_spt_weight,
        fg_tmp_weight=args.fg_tmp_weight,
        bg_tmp_weight=args.bg_tmp_weight,
        grad_clamp=args.grad_clamp,
        guidance_end=args.guidance_end,
        fg_patch_size=args.fg_patch_size,
        bg_patch_size=args.bg_patch_size,
        bg_loss_type=args.bg_loss_type,
        fg_grad_masking=args.fg_grad_masking,
        bg_grad_masking=args.bg_grad_masking,
        use_sds=args.use_sds,
        use_null_for_orig=args.use_null_for_orig,
        use_fg_attn_map=args.use_fg_attn_map,
        bg_scheduling=args.bg_scheduling,
    )
    zts = traj["zts"]
    z0 = zts[-1].to(device, dtype)
    x0 = vae.decode(z0, num_frames=num_frames)

    save_sample(
        x0[0],
        fps=save_fps,
        save_path=str(example_dir),
        save_image_together=args.save_image_together,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default=0, type=int, help="abuse the word for the index of GPU"
    )
    parser.add_argument(
        "--cfg_path", default="../configs/opensora-v1-2/inference/sample.py"
    )
    parser.add_argument("--dit_path")
    parser.add_argument("--vae_path")

    parser.add_argument("--resolution", default="720p")
    parser.add_argument("--aspect_ratio", default="9:16")
    parser.add_argument("--aes", type=float, default=None)
    parser.add_argument("--flow", type=float, default=None)
    parser.add_argument("--camera_motion", type=str, default=None)
    parser.add_argument("--num_frames", type=str, default="2s")

    parser.add_argument("--src_zts_path", type=str)
    parser.add_argument("--mask_dir_path", type=str)
    parser.add_argument("--tag", type=str)
    parser.add_argument("--prompt", type=str)
    parser.add_argument("--prompt_path", type=str)
    parser.add_argument(
        "--output_top_dir",
        type=str,
        help="full path to the output video file without .mp4",
    )
    parser.add_argument("--save_interval", type=int, default=4)
    parser.add_argument("--save_image_together", action="store_true")
    parser.add_argument("--save_depth_visualization", action="store_true")

    parser.add_argument("--seed", type=int, default=63)
    parser.add_argument("--start_from_same_zT", action="store_true")

    # translation
    parser.add_argument("--tx", type=float, default=0)
    parser.add_argument("--ty", type=float, default=0)
    parser.add_argument("--tz", type=float, default=0)

    parser.add_argument("--rot_axis", default=[0,1,0], nargs=3, type=float)
    parser.add_argument("--rot_angle", type=float, default=0)

    ## optimization
    parser.add_argument(
        "--guidance_type",
        type=str,
        default="feature",
        choices=["feature", "zt", "z0", "warped_feature", "warped_latent"],
    )
    parser.add_argument(
        "--feature_type", nargs="+", default=["query", "key", "value"]
    )  # feature, query, key, value
    parser.add_argument("--sequential_update", action="store_true")
    parser.add_argument("--use_src_z0_only", action="store_true")

    parser.add_argument("--lr", type=float, default=650)
    parser.add_argument("--bg_lr", type=float, default=100)

    parser.add_argument("--fg_spt_weight", type=float, default=1)
    parser.add_argument("--bg_spt_weight", type=float, default=1)
    parser.add_argument("--fg_tmp_weight", type=float, default=0)
    parser.add_argument("--bg_tmp_weight", type=float, default=0)

    parser.add_argument("--bg_masking_end", type=int, default=3)
    parser.add_argument("--fg_masking_end", type=int, default=0)
    parser.add_argument("--guidance_end", type=int, default=20)
    parser.add_argument("--num_opt_iter", type=int, default=1)
    parser.add_argument("--weight_scheduling", type=str, default=None)

    parser.add_argument("--feature_block_start_idx", type=int, default=0)
    parser.add_argument("--feature_block_end_idx", type=int, default=14)
    parser.add_argument("--feature_block_interval", type=int, default=1)

    parser.add_argument("--fg_block_start_idx", type=int, default=0)
    parser.add_argument("--fg_block_end_idx", type=int, default=28)
    parser.add_argument("--fg_block_interval", type=int, default=1)

    parser.add_argument("--orig_obj_random_init", type=int, default=1)
    parser.add_argument("--orig_obj_var_denominator", type=float, default=1)
    parser.add_argument("--every_k_frame_random_init", type=int, default=-1)
    parser.add_argument("--grad_clamp", type=float, default=-1)

    parser.add_argument("--pc_mask_method", choices=["bbox", "sam", "sam_max_filter"], default="sam_max_filter")
    parser.add_argument("--max_filter_kernel_size", type=int, default=5)
    parser.add_argument("--max_filter_iter", type=int, default=3)

    parser.add_argument(
        "--bg_loss_type", type=str, choices=["global", "local"], default="global"
    )
    parser.add_argument("--fg_patch_size", type=int, default=1)
    parser.add_argument("--bg_patch_size", type=int, default=9)
    parser.add_argument("--fg_grad_masking", type=int, default=0)
    parser.add_argument("--bg_grad_masking", type=int, default=0)
    parser.add_argument("--use_null_for_orig", type=int, default=1)
    parser.add_argument("--use_fg_attn_map", type=int, default=0)
    parser.add_argument("--bg_scheduling", type=int, default=0)
    parser.add_argument("--occlusion_aware", type=int, default=1)
    parser.add_argument("--use_temporal", type=int, default=0)
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce peak VRAM (trades compute for memory).",
    )
    args = parser.parse_args()
    main(args)
