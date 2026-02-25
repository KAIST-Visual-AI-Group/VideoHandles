import argparse
import os
import pickle
import sys
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.device import to_numpy
from dust3r.utils.geometry import geotrf
from dust3r.utils.image import load_images


def pts_to_uv(pts, output_size, intrinsics):
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]

    u = pts[:, 0] * fx / pts[:, 2] + cx
    v = pts[:, 1] * fy / pts[:, 2] + cy
    u = np.around(np.clip(u, 0, output_size[1] - 1)).astype(int)
    v = np.around(np.clip(v, 0, output_size[0] - 1)).astype(int)

    return u, v


def get_pts_mask(pts, output_size, extrinsics, intrinsics, img_mask):
    pts_mask = np.full(pts.shape[0], 0).astype(np.float32)
    pts = geotrf(extrinsics, pts)
    pts_u, pts_v = pts_to_uv(pts, output_size, intrinsics)

    for i in range(pts.shape[0]):
        u = pts_u[i]
        v = pts_v[i]
        if img_mask[v, u] > 0:
            pts_mask[i] = 1

    return pts_mask


def pts_to_depthmap(
    pts,
    output_size,
    extrinsics=None,
    intrinsics=None,
    pts_mask=None,
    obj_transform=None,
    pts_col=None,
):
    depth_map = np.full((*output_size, 3), 1).astype(np.float32)
    rgb_map = np.full((*output_size, 3), 0).astype(np.float32)
    valid_map = np.full(output_size, 0).astype(bool)
    obj_rgb_map = np.full((*output_size, 3), 0).astype(np.float32)
    obj_mask_map = np.full((*output_size, 3), 0).astype(np.float32)

    if extrinsics is None:
        extrinsics = np.eye(4)
    if obj_transform is None:
        obj_transform = np.eye(4)

    pts_obj = geotrf(obj_transform, pts.copy())
    pts_obj = geotrf(extrinsics, pts_obj)
    u_obj, v_obj = pts_to_uv(pts_obj, intrinsics)

    pts = geotrf(extrinsics, pts)
    u, v = pts_to_uv(pts, intrinsics)

    for i in range(pts.shape[0]):
        # if pts[i,2] < 0:
        #     continue
        valid_map[v[i], u[i]] = True
        if pts_mask is not None:
            if pts_mask[i]:  # 1: selected
                obj_rgb_map[v_obj[i], u_obj[i]] = pts_col[i]
                obj_mask_map[v_obj[i], u_obj[i]] = 1

        if pts[i, 2] < depth_map[v[i], u[i], 0]:
            depth_map[v[i], u[i]] = pts[i, 2]
            rgb_map[v[i], u[i]] = pts_col[i]
    return depth_map, rgb_map, valid_map, obj_rgb_map, obj_mask_map


def main(args):
    st_time = time.time()

    H, W = args.H, args.W
    output_size = (H, W)

    device = torch.device(f"cuda:{args.gpu}")
    weights_path = args.weights_path

    model = AsymmetricCroCo3DStereo.from_pretrained(weights_path).to(device)

    input_folder = args.input_folder
    assert Path(input_folder).exists(), f"{input_folder} not exists."

    image_extensions = [".jpg", ".jpeg", ".png", ".gif", ".bmp"]
    input_files = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if os.path.isfile(os.path.join(input_folder, f))
    ]
    input_files = [
        f for f in input_files if os.path.splitext(f)[1].lower() in image_extensions
    ]

    input_files = sorted(input_files)
    if args.num_max_frames is not None:
        N = len(input_files)
        interval = N / args.num_max_frames
        indices = [int(i * interval) for i in range(args.num_max_frames)]
        input_files = input_files[indices]

    if len(input_files) == 0:
        print("No image files found")
        raise ValueError

    torch.backends.cuda.matmul.allow_tf32 = True

    batch_size = 1
    silent = False
    image_size = 512

    schedule = "linear"
    niter = "niter"
    scenegraph_type = "swin-3"
    square_ok = True

    imgs = load_images(
        input_files, size=image_size, square_ok=square_ok, verbose=not silent
    )
    pairs = make_pairs(
        imgs, scene_graph=scenegraph_type, prefilter=None, symmetrize=True
    )

    output = inference(pairs, model, device, batch_size=batch_size, verbose=not silent)

    mode = (
        GlobalAlignerMode.PointCloudOptimizer
        if len(imgs) > 2
        else GlobalAlignerMode.PairViewer
    )

    scene = global_aligner(output, device=device, mode=mode, verbose=not silent)

    lr = 0.01
    niter = 300

    if mode == GlobalAlignerMode.PointCloudOptimizer:
        loss = scene.compute_global_alignment(
            init="mst", niter=niter, schedule=schedule, lr=lr
        )

    def list_to_np(data):
        if isinstance(data, list):
            return np.stack(data, 0)
        return data

    pts3ds = list_to_np(to_numpy(scene.get_pts3d()))
    masks = list_to_np(to_numpy(scene.get_masks()))
    rgbimgs = list_to_np(to_numpy(scene.imgs))
    cams2world = list_to_np(to_numpy(scene.get_im_poses()))
    extrinsics = np.linalg.inv(cams2world)
    intrinsics = list_to_np(to_numpy(scene.get_intrinsics()))

    pts3d = np.concatenate([p[m] for p, m in zip(pts3ds, masks)])
    col = np.concatenate([p[m] for p, m in zip(rgbimgs, masks)])

    mask2d_view_idx = 0
    img_path = Path(input_files[mask2d_view_idx])
    mask_dir = list(img_path.parent.glob("sam-masks*"))[0]
    mask_path = mask_dir / img_path.name
    assert mask_path.exists(), f"{mask_path} not exists."
    mask_img = Image.open(mask_path).resize((H, W))

    img_mask = np.array(mask_img).astype(np.float32) / 255.0  # [0,1]
    pts_mask = get_pts_mask(
        pts3d,
        output_size,
        extrinsics[mask2d_view_idx],
        intrinsics[mask2d_view_idx],
        img_mask,
    )

    print(time.time() - st_time, "seconds")

    data = {
        "pts_mask": pts_mask,
        "extrinsics": extrinsics,
        "intrinsics": intrinsics,
        "pts3d": pts3d,
        "col": col,
        "output_size": output_size,
    }

    with open(Path(input_folder) / "3d_mask.pkl", "wb") as f:
        pickle.dump(data, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--weights_path",
        type=str,
        default="./checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth",
    )
    parser.add_argument("--input_folder", type=str)
    parser.add_argument("--num_max_frames", type=int)
    parser.add_argument("--H", type=int, default=512)
    parser.add_argument("--W", type=int, default=512)

    args = parser.parse_args()
    main(args)
