import sys
from jutils import imageutil
import traceback
import matplotlib.pyplot as plt
import cv2
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Literal

import numpy as np
import torch
import torch.nn.functional as F

# dust3r is installed as a package (see requirements.txt)
from dust3r.utils.geometry import geotrf
from jutils import sysutil
from PIL import Image, ImageFilter
from torch.autograd import grad
from torchvision.transforms.functional import pil_to_tensor
from torchvision.utils import save_image
from tqdm import tqdm

from opensora.datasets.utils import save_sample
from opensora.schedulers.rf.rectified_flow import timestep_transform

cmap = plt.get_cmap("viridis")

def enlarge_mask(img, kernel_size=5, iter=3):
    for _ in range(iter):
        img = img.filter(ImageFilter.MaxFilter(kernel_size))
    return img

def get_opensora_latent_indices(indices, micro_frame_size=17):
    selected_indices = []
    for i in range(0, len(indices), micro_frame_size):
        x = indices[i : i + micro_frame_size]
        x_pad = np.concatenate([[-1, -1, -1], x])
        # x_selected = x_pad[::4]
        x_selected = x_pad[1::4]
        x_selected[0] = x_pad[3]
        selected_indices.append(x_selected)

    selected_indices = np.concatenate(selected_indices)
    return selected_indices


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


def pts_to_uv(pts, output_size, intrinsics, clip_uv=True):
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]

    u = pts[:, 0] * fx / pts[:, 2] + cx
    v = pts[:, 1] * fy / pts[:, 2] + cy
    if clip_uv:
        u = np.clip(u, 0, output_size[1] - 1)
        v = np.clip(v, 0, output_size[0] - 1)
    u = np.around(u).astype(int)
    v = np.around(v).astype(int)

    return u, v


def convert_tf_to_global(global_pts, extr, tf_cam, normalize=True):
    """
    tf_cam: tf in camera coordinate
    translations are normalized within [0,1]
    """
    E = extr
    if normalize:
        cam_pts = geotrf(extr, global_pts)
        cam_min, cam_max = cam_pts.min(0), cam_pts.max(0)
        tf_cam[:3, -1] = tf_cam[:3, -1] * (cam_max - cam_min)

    return np.linalg.inv(E) @ tf_cam @ E


def global_tf_to_cam_tf(tf_global, extr_tgt):
    """
    extr0: usd in convert_tf_to_global
    extr_tgt: target view
    """
    E = extr_tgt
    return E @ tf_global @ np.linalg.inv(E)



def get_broadcasted_idx_tuple(idx_tuple, ndim_of_input_tensor):
    n = ndim_of_input_tensor
    k = len(idx_tuple)
    new_idx_tuple = []
    for i in range(k):
        new_shape = [1] * (n - k) + list(idx_tuple[i].shape)
        new_idx_tuple.append(idx_tuple[i].view(new_shape))

    broadcasted_shape = torch.broadcast_shapes(*[t.shape for t in new_idx_tuple])
    broadcasted_index_tensors = [t.expand(broadcasted_shape) for t in new_idx_tuple]
    full_idx = tuple(slice(None) for _ in range(n - k)) + tuple(
            broadcasted_index_tensors
            )
    return full_idx

def get_broadcasted_idx_tuple_v2(idx_tuple, ndim_of_input_tensor):
    n = ndim_of_input_tensor
    k = len(idx_tuple)
    prepend = [slice(None) for _ in range(n - k)]
    
    return prepend + idx_tuple

def chk_index_validity(u, v, h, w):
    return u >= 0 and u < w and v >= 0 and v < h


def interpolate_uv(u, v, input_h, input_w, output_h, output_w):
    u = np.around(u / input_w * output_w).astype(int)
    v = np.around(v / input_h * output_h).astype(int)

    return u, v

def compute_3d_correspondence_per_frame(pts, pts_trans, pts_mask,
                                        frame_idx, extrinsics, intrinsics,
                                        num_frames, img_h, img_w):
    extr = extrinsics[frame_idx]
    intr = intrinsics[frame_idx]

    # 1. map global points to a camera coordinate system
    pts_cam = geotrf(extr, pts)
    pts_trans_cam = geotrf(extr, pts_trans)

    # 2. compute uv coordinate per point using a pinhole camera system.
    u_cam, v_cam = pts_to_uv(pts_cam, (img_h, img_w), intr, clip_uv=False)
    u_trans_cam, v_trans_cam = pts_to_uv(pts_trans_cam, (img_h, img_w), intr, clip_uv=False)
    
    def chk_uv_validity(u_coord: int, v_coord: int):
        return v_coord < img_h and v_coord >= 0 and u_coord < img_w and u_coord >= 0

    # 3. render depth maps
    depth_map = np.full((img_h, img_w), np.inf)
    depth_mask = np.full((img_h, img_w), False)
    modified_depth_mask = np.full((img_h, img_w), False)
    masked_pts_visible_mask = np.full_like(pts_mask, False)
    depth_set_by = np.full((img_h, img_w), -1, dtype=np.int64)

    depth_map_trans = np.full((img_h, img_w), np.inf)
    depth_mask_trans = np.full((img_h, img_w), False)
    modified_depth_mask_trans = np.full((img_h, img_w), False)
    masked_pts_visible_mask_trans = np.full_like(pts_mask, False) # occlusion-aware pts mask
    depth_set_by_trans = np.full((img_h, img_w), -1, dtype=np.int64)

    num_points = pts.shape[0]
    for i in range(num_points):
        if chk_uv_validity(u_cam[i], v_cam[i]):
            if pts_cam[i,2] < depth_map[v_cam[i], u_cam[i]]:
                depth_map[v_cam[i], u_cam[i]] = pts_cam[i,2]
                if pts_mask[i]:
                    masked_pts_visible_mask[i] = True
                    if depth_set_by[v_cam[i], u_cam[i]] >= 0:
                        masked_pts_visible_mask[depth_set_by[v_cam[i], u_cam[i]]] = False
                    depth_mask[v_cam[i], u_cam[i]] = True
                    modified_depth_mask[v_cam[i], u_cam[i]] = True
                    depth_set_by[v_cam[i], u_cam[i]] = i
                elif modified_depth_mask[v_cam[i], u_cam[i]]:
                    depth_mask[v_cam[i], u_cam[i]] = False
                    if depth_set_by[v_cam[i], u_cam[i]] >= 0:
                        masked_pts_visible_mask[depth_set_by[v_cam[i], u_cam[i]]] = False
                    depth_set_by[v_cam[i], u_cam[i]] = i

        if chk_uv_validity(u_trans_cam[i], v_trans_cam[i]):
            if pts_trans_cam[i, 2] < depth_map_trans[v_trans_cam[i], u_trans_cam[i]]:
                depth_map_trans[v_trans_cam[i], u_trans_cam[i]] = pts_trans_cam[i, 2]
                if pts_mask[i]:
                    masked_pts_visible_mask_trans[i] = True
                    if depth_set_by_trans[v_trans_cam[i], u_trans_cam[i]] >= 0:
                        masked_pts_visible_mask_trans[depth_set_by_trans[v_trans_cam[i], u_trans_cam[i]]] = False
                    depth_mask_trans[v_trans_cam[i], u_trans_cam[i]] = True
                    modified_depth_mask_trans[v_trans_cam[i], u_trans_cam[i]] = True
                    depth_set_by_trans[v_trans_cam[i], u_trans_cam[i]] = i
                elif modified_depth_mask_trans[v_trans_cam[i], u_trans_cam[i]]:
                    depth_mask_trans[v_trans_cam[i], u_trans_cam[i]] = False
                    if depth_set_by[v_trans_cam[i], u_trans_cam[i]] >= 0:
                        masked_pts_visible_mask_trans[depth_set_by_trans[v_trans_cam[i], u_trans_cam[i]]] = False
                    depth_set_by_trans[v_trans_cam[i], u_trans_cam[i]] = i

    indices_selected = []
    new_indices_selected = []
    for i in range(num_points):
        if not chk_uv_validity(u_cam[i], v_cam[i]):
            continue
        if not chk_uv_validity(u_trans_cam[i], v_trans_cam[i]):
            continue
        if masked_pts_visible_mask[i] and masked_pts_visible_mask_trans[i]:
            indices_selected.append((frame_idx, v_cam[i], u_cam[i]))
            new_indices_selected.append((frame_idx, v_trans_cam[i], u_trans_cam[i]))
          
    return indices_selected, new_indices_selected, depth_mask, depth_mask_trans, depth_map, depth_map_trans

def compute_3d_correspondence_per_frame_v2(pts, pts_trans, pts_mask,
                                        frame_idx, extrinsics, intrinsics,
                                        num_frames, img_h, img_w, occlusion_aware=False, verbose=False):
    extr = extrinsics[frame_idx]
    intr = intrinsics[frame_idx]

    # 1. map global points to a camera coordinate system
    pts_cam = geotrf(extr, pts)
    pts_trans_cam = geotrf(extr, pts_trans)
    
    ### only move foreground points
    if occlusion_aware:
        pts_trans_cam = np.where((pts_mask > 0)[...,None], pts_trans_cam, pts_cam)

    # 2. compute uv coordinate per point using a pinhole camera system.
    u_cam, v_cam = pts_to_uv(pts_cam, (img_h, img_w), intr, clip_uv=False)
    u_trans_cam, v_trans_cam = pts_to_uv(pts_trans_cam, (img_h, img_w), intr, clip_uv=False)
    def chk_uv_validity(u_coord: int, v_coord: int):
        return v_coord < img_h and v_coord >= 0 and u_coord < img_w and u_coord >= 0

    # 3. render depth maps
    depth_map = np.full((img_h, img_w), np.inf)
    depth_mask = np.full((img_h, img_w), False)
    modified_depth_mask = np.full((img_h, img_w), False)
    masked_pts_visible_mask = np.full_like(pts_mask, False)
    depth_set_by = np.full((img_h, img_w), -1, dtype=np.int64)

    depth_map_trans = np.full((img_h, img_w), np.inf)
    depth_mask_trans = np.full((img_h, img_w), False)
    modified_depth_mask_trans = np.full((img_h, img_w), False)
    masked_pts_visible_mask_trans = np.full_like(pts_mask, False) # occlusion-aware pts mask
    depth_set_by_trans = np.full((img_h, img_w), -1, dtype=np.int64)

    num_points = pts.shape[0]
    for i in range(num_points):
        for _u, _v, _pts, _depth_map, _masked_pts_visible_mask, _depth_set_by, _modified_depth_mask, _depth_mask in zip(
            [u_cam, u_trans_cam], [v_cam, v_trans_cam], [pts_cam, pts_trans_cam],
            [depth_map, depth_map_trans], [masked_pts_visible_mask, masked_pts_visible_mask_trans],
            [depth_set_by, depth_set_by_trans], [modified_depth_mask, modified_depth_mask_trans],
            [depth_mask, depth_mask_trans]):
            
            if chk_uv_validity(_u[i], _v[i]):
                if _pts[i,2] < _depth_map[_v[i], _u[i]]:
                    _depth_map[_v[i], _u[i]] = _pts[i,2]
                    if pts_mask[i]:
                        _masked_pts_visible_mask[i] = True
                        if _depth_set_by[_v[i], _u[i]] >= 0:
                            _masked_pts_visible_mask[_depth_set_by[_v[i], _u[i]]] = False
                        _depth_mask[_v[i], _u[i]] = True
                        _modified_depth_mask[_v[i], _u[i]] = True
                        _depth_set_by[_v[i], _u[i]] = i
                    elif _modified_depth_mask[_v[i], _u[i]]:
                        _depth_mask[_v[i], _u[i]] = False
                        if _depth_set_by[_v[i], _u[i]] >= 0:
                            _masked_pts_visible_mask[_depth_set_by[_v[i], _u[i]]] = False
                        _depth_set_by[_v[i], _u[i]] = i


    indices_selected = []
    new_indices_selected = []
    pts_indices_in_tgt_mask = depth_set_by_trans[depth_mask_trans.astype(bool)]
    for i in pts_indices_in_tgt_mask:
        if not chk_uv_validity(u_cam[i], v_cam[i]):
            continue
        if not depth_mask[v_cam[i], u_cam[i]]:
            continue

        assert chk_uv_validity(u_cam[i], v_cam[i])
        assert chk_uv_validity(u_trans_cam[i], v_trans_cam[i])

        indices_selected.append((frame_idx, v_cam[i], u_cam[i]))
        new_indices_selected.append((frame_idx, v_trans_cam[i], u_trans_cam[i]))
    
    if verbose:
        print(f"{frame_idx}-frame done")
    return indices_selected, new_indices_selected, depth_mask, depth_mask_trans, depth_map, depth_map_trans


def compute_3d_correspondence_mp(pts, pts_mask, image_h, image_w, image_f,
                                 latent_h, latent_w, latent_f, extrinsics, intrinsics,
                                 obj_transform, mask_pil_img=None, fast=True):
    if mask_pil_img is not None:
        mask_img = mask_pil_img.resize((image_w, image_h))
        img_mask = np.array(mask_img).astype(np.float32) / 255.0
        pts_mask = get_pts_mask(
            pts,
            (image_h, image_w),
            extrinsics[0],
            intrinsics[0],
            img_mask
        )
    else:
        assert pts_mask is not None

    if obj_transform is None:
        obj_transform = np.eye(4)

    pts_trans = geotrf(obj_transform, pts)
    selected_frames = get_opensora_latent_indices(np.arange(image_f))
    if fast:
        args = [(pts, pts_trans, pts_mask, frame_idx, extrinsics, intrinsics, image_f, image_h, image_w) for frame_idx in selected_frames]
    else:
        args = [(pts, pts_trans, pts_mask, frame_idx, extrinsics, intrinsics, image_f, image_h, image_w) for frame_idx in range(image_f)]

    work_func = compute_3d_correspondence_per_frame
    with mp.Pool(mp.cpu_count()) as pool:
        res = pool.starmap_async(work_func, args)
        res = res.get()
    
    indices_selected = []
    new_indices_selected = []
    latent_obj_mask = []
    trans_mask_f_frame = res[0][3]
    for data in res:
        idx, new_idx, depth_mask, depth_mask_trans, depth, depth_trans = data
        if idx[0][0] in selected_frames:
            idx_of_crnt_frame_in_latent = int(np.where(selected_frames == idx[0][0])[0][0])
            # interpolate spatial
            def idx_interpolate(idx):
                idx = np.array(idx)
                idx[:,0] = idx_of_crnt_frame_in_latent
                idx[:,1] = (idx[:,1] / image_h * latent_h).clip(0, latent_h)
                idx[:,2] = (idx[:,2] / image_w * latent_w).clip(0, latent_w)
                idx = idx.astype(int)
                idx = idx.tolist()
                return idx
            def get_unique_list_elem(list_of_list):
                return list(dict.fromkeys(tuple(lst) for lst in list_of_list))

            idx = idx_interpolate(idx)
            new_idx = idx_interpolate(new_idx)
            # idx = get_unique_list_elem(idx)
            # new_idx = get_unique_list_elem(new_idx)

            indices_selected += idx
            new_indices_selected += new_idx

            depth_mask = depth_mask.astype(np.float32)
            latent_mask = cv2.resize(depth_mask, (latent_h, latent_w), interpolation=cv2.INTER_LINEAR)
            latent_obj_mask.append(latent_mask)

    latent_obj_mask = np.stack(latent_obj_mask, 0).astype(np.float32)
    latent_obj_mask = (latent_obj_mask > 0.5).astype(np.float32)
    latent_obj_mask = torch.from_numpy(latent_obj_mask)[None][None]

    filtered_indices_selected = []
    filtered_new_indices_selected = []
    unique_pairs = set()
    for idx, new_idx in zip(indices_selected, new_indices_selected):
        pair = "_".join([str(x) for x in idx]) + "_" + "_".join([str(x) for x in new_idx])
        unique_pairs.add(pair)

    for pair in unique_pairs:
        integers = [int(x) for x in pair.split("_")]
        idx = integers[:3]
        new_idx = integers[3:]
        assert len(idx) == 3, f"{len(idx)}"
        assert len(new_idx) == 3, f"{len(new_idx)}"

        filtered_indices_selected.append(idx)
        filtered_new_indices_selected.append(new_idx)
    indices_selected = filtered_indices_selected
    new_indices_selected = filtered_new_indices_selected
    
    indices_selected = torch.tensor(indices_selected).long()
    new_indices_selected = torch.tensor(new_indices_selected).long()
    indices_selected = split_idx_tensor_to_tuple(indices_selected)
    new_indices_selected = split_idx_tensor_to_tuple(new_indices_selected)

    return indices_selected, new_indices_selected, latent_obj_mask, trans_mask_f_frame

# it always works in the latent space
def compute_3d_correspondence_mp_v2(pts, pts_mask, image_h, image_w, image_f,
                                 latent_h, latent_w, latent_f, extrinsics, intrinsics,
                                 obj_transform, mask_pil_img=None, occlusion_aware=False,verbose=False):
    if mask_pil_img is not None:
        mask_img = mask_pil_img.resize((image_w, image_h))
        img_mask = np.array(mask_img).astype(np.float32) / 255.0
        pts_mask = get_pts_mask(
            pts,
            (image_h, image_w),
            extrinsics[0],
            intrinsics[0],
            img_mask
        )
    else:
        assert pts_mask is not None

    if obj_transform is None:
        obj_transform = np.eye(4)

    """ without rotation previous version """
    # pts_trans = geotrf(tf_global, pts)
    """<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"""
    """ new version with rotation """
    masked_pts = pts[pts_mask==True]
    centroid = np.mean(masked_pts, axis=0)

    translated_pts = pts - centroid
    tf_rot_only = np.eye(4)
    tf_rot_only[:3,:3] = obj_transform[:3,:3]
    
    tf_trans_only = obj_transform[:3,-1]
    pts_rotated = geotrf(tf_rot_only, translated_pts)
    pts_trans = pts_rotated + centroid + tf_trans_only

    selected_frames = get_opensora_latent_indices(np.arange(image_f))
    
    assert latent_h == latent_w
    intrinsics[:,:2] = intrinsics[:,:2] / image_h * latent_h
    args = [(pts, pts_trans, pts_mask, frame_idx, extrinsics, intrinsics, image_f, latent_h, latent_w, occlusion_aware, verbose) for frame_idx in selected_frames]

    work_func = compute_3d_correspondence_per_frame_v2
    # with mp.Pool(mp.cpu_count()) as pool:
        # res = pool.starmap_async(work_func, args)
        # res = res.get()
    res = []
    for x in args:
        res.append(work_func(*x))
    
    indices_selected = []
    new_indices_selected = []
    latent_obj_mask = []
    latent_obj_mask_trans = []
    for data in res:
        idx, new_idx, depth_mask, depth_mask_trans, depth, depth_trans = data
        if idx[0][0] in selected_frames:
            idx_of_crnt_frame_in_latent = int(np.where(selected_frames == idx[0][0])[0][0])

            idx = np.array(idx)
            idx[:,0] = idx_of_crnt_frame_in_latent
            idx = idx.tolist()

            new_idx = np.array(new_idx)
            new_idx[:,0] = idx_of_crnt_frame_in_latent
            new_idx = new_idx.tolist()

            indices_selected += idx
            new_indices_selected += new_idx

            latent_mask = depth_mask.astype(np.float32)
            latent_obj_mask.append(latent_mask)

            latent_mask_trans = depth_mask_trans.astype(np.float32)
            latent_obj_mask_trans.append(latent_mask_trans)

    latent_obj_mask = np.stack(latent_obj_mask, 0).astype(np.float32)
    latent_obj_mask = (latent_obj_mask > 0.5).astype(np.float32)
    latent_obj_mask = torch.from_numpy(latent_obj_mask)[None][None]

    latent_obj_mask_trans = np.stack(latent_obj_mask_trans, 0).astype(np.float32)
    latent_obj_mask_trans = (latent_obj_mask_trans > 0.5).astype(np.float32)
    latent_obj_mask_trans = torch.from_numpy(latent_obj_mask_trans)[None][None]

    indices_selected = torch.tensor(indices_selected).long()
    new_indices_selected = torch.tensor(new_indices_selected).long()
    indices_selected = split_idx_tensor_to_tuple(indices_selected)
    new_indices_selected = split_idx_tensor_to_tuple(new_indices_selected)

    return indices_selected, new_indices_selected, latent_obj_mask, latent_obj_mask_trans

def compute_3d_correspondence_v1(
    pts,
    pts_mask,
    image_h,
    image_w,
    latent_h,
    latent_w,
    latent_f,
    extrinsics,
    intrinsics,
    obj_transform=None,
    recompute_mask=False,
    mask_pil_img=None,  # Assume it's the first frame's one.
):
    """
    Input:
        extrinsics: [NUM_VIEW, 4, 4]
        intrinsics: [NUM_VIEW, 3, 3]
    """
    if recompute_mask:
        print(f"[!] Recompute pts_mask")
        mask_img = mask_pil_img.resize((image_w, image_h))
        img_mask = np.array(mask_img).astype(np.float32) / 255.0
        pts_mask = get_pts_mask(
            pts,
            (image_h, image_w),
            extrinsics[0],
            intrinsics[0],
            img_mask,
        )

    if obj_transform is None:
        obj_transform = np.eye(4)

    pts_trans = geotrf(obj_transform, pts.copy())

    indices_selected = []
    new_indices_selected = []
    latent_obj_mask = np.full((latent_f, latent_h, latent_w), 0).astype(np.float32)
    selected_frames = get_opensora_latent_indices(np.arange(extrinsics.shape[0]))
    for ii, frame_idx in tqdm(enumerate(selected_frames)):
        if frame_idx == -1:
            latent_obj_mask[ii] = 1
            continue
        extr = extrinsics[frame_idx]
        intr = intrinsics[frame_idx]
        pts_trans_i = geotrf(extr, pts_trans)
        u_trans_i, v_trans_i = pts_to_uv(
            pts_trans_i, (image_h, image_w), intr, clip_uv=False
        )
        u_trans_i, v_trans_i = interpolate_uv(
            u_trans_i,
            v_trans_i,
            input_h=image_h,
            input_w=image_w,
            output_h=latent_h,
            output_w=latent_w,
        )

        pts_i = geotrf(extr, pts)
        u_i, v_i = pts_to_uv(pts_i, (image_h, image_w), intr, clip_uv=False)
        u_i, v_i = interpolate_uv(
            u_i,
            v_i,
            input_h=image_h,
            input_w=image_w,
            output_h=latent_h,
            output_w=latent_w,
        )

        depth_map_i = np.full((latent_h, latent_w), np.inf)
        depth_map_trans_i = np.full((latent_h, latent_w), np.inf)
        
        def chk_uv_validity(u, v):
            return v < latent_h and v >= 0 and u < latent_w and u >= 0

        # src_chk_duplicated = []
        # tgt_chk_duplicated = []
        corres_cache = []
        num_points = pts_i.shape[0]
        for j in range(num_points):
            if chk_uv_validity(u_i[j], v_i[j]):
                if pts_i[j,2] < depth_map_i[v_i[j], u_i[j]]:
                    depth_map_i[v_i[j], u_i[j]] = pts_i[j,2]
            if chk_uv_validity(u_trans_i[j], v_trans_i[j]):
                if pts_trans_i[j,2] < depth_map_trans_i[v_trans_i[j], u_trans_i[j]]:
                    depth_map_trans_i[v_trans_i[j], u_trans_i[j]] = pts_trans_i[j,2]

            if pts_mask[j]:
                # choose only valid index
                if chk_uv_validity(u_i[j], v_i[j]):
                    latent_obj_mask[ii, v_i[j], u_i[j]] = 1

                    if chk_uv_validity(u_trans_i[j], v_trans_i[j]):
                        # update if the current depth is smaler.
                        src_key = f"{ii}_{v_i[j]}_{u_i[j]}"
                        tgt_key = f"{ii}_{v_trans_i[j]}_{u_trans_i[j]}"
                        crnt_src_depth = depth_map_i[v_i[j], u_i[j]]
                        crnt_tgt_depth = depth_map_trans_i[v_trans_i[j], u_trans_i[j]]
                        corres_cache.append((src_key, tgt_key, crnt_src_depth, crnt_tgt_depth))


                        """
                        original heuristic way
                        """
                        # # key = f"{v_i[j]}_{u_i[j]}_{v_trans_i[j]}_{u_trans_i[j]}"
                        # src_key = f"{v_i[j]}_{u_i[j]}"
                        # if src_key in src_chk_duplicated:
                        #     continue
                        # tgt_key = f"{v_trans_i[j]}_{u_trans_i[j]}"
                        # if tgt_key in tgt_chk_duplicated:
                        #     continue

                        # # chk_duplicated.append(key)
                        # src_chk_duplicated.append(src_key)
                        # tgt_chk_duplicated.append(tgt_key)
                        # indices_selected.append((ii, v_i[j], u_i[j]))
                        # new_indices_selected.append((ii, v_trans_i[j], u_trans_i[j]))
                        """
                        #####################
                        """
        # leave only one source having the smallest depth for each target
        tgt_key_to_idx = defaultdict()
        tgt_key_to_src_depth = defaultdict(lambda: 1000.)
        for idx in range(len(corres_cache)):
            src_key, tgt_key, src_depth, tgt_depth = corres_cache[idx]
            if tgt_key_to_src_depth[tgt_key] > src_depth:
                tgt_key_to_src_depth[tgt_key] = src_depth
                tgt_key_to_idx[tgt_key] = idx
        
        filtered_corres_cache = []
        for k, v in tgt_key_to_idx.items():
            filtered_corres_cache.append(corres_cache[v])
        
        corres_cache = filtered_corres_cache
        src_key_to_idx = defaultdict()
        src_key_to_tgt_depth = defaultdict(lambda: 1000.)
        for idx in range(len(corres_cache)):
            src_key, tgt_key, src_depth, tgt_depth = corres_cache[idx]
            if src_key_to_tgt_depth[src_key] > tgt_depth:
                src_key_to_tgt_depth[src_key] = tgt_depth
                src_key_to_idx[src_key] = idx
        
        def key_to_idx(key):
            return tuple([int(x) for x in key.split("_")])
        for k, v in src_key_to_idx.items():
            src_key, tgt_key, src_depth, tgt_depth = corres_cache[v]
            indices_selected.append(key_to_idx(src_key))
            new_indices_selected.append(key_to_idx(tgt_key))

    # (num_of_idx, 3) last dim: (T,H,W)
    indices_selected = torch.tensor(indices_selected).long()
    new_indices_selected = torch.tensor(new_indices_selected).long()

    indices_selected = split_idx_tensor_to_tuple(indices_selected)
    new_indices_selected = split_idx_tensor_to_tuple(new_indices_selected)

    latent_obj_mask = torch.from_numpy(latent_obj_mask)
    latent_obj_mask = latent_obj_mask[None][None]

    return indices_selected, new_indices_selected, latent_obj_mask


def reshape_and_resize_feature(feat, zT, zH, zW):
    """
    feat: [B,T*H/2*W/2,C] or [B,C,T,H,W]
    when ndim is 3:
        Assume feat is divided by 2x2 kernel in H and W.
    when ndim is 5:
        assume final output
    return: [B,C,T,H,W]
    """
    if feat.ndim == 3:
        B, N, C = feat.shape
        feat = feat.reshape(B * zT, zH // 2, zW // 2, C).permute(
            0, 3, 1, 2
        )  # [B*T,C,H,W]
        feat = F.interpolate(feat, size=(zH, zW), mode="bilinear")
        feat = feat.reshape(B, zT, C, zH, zW).transpose(1, 2)  # [B,C,T,H,W]
    elif feat.ndim == 5:
        B, C, T, H, W = feat.shape
        feat = feat[:, :4]  # discard variance prediction term. Use only noise pred.
        return feat
    return feat


def maskpaths2latentmask(
    mask_paths,
    latent_size,
    as_bbox=False,
    bbox_padding_size=0,
    interpolate_mode: Literal["nearest", "trilinear"] = "nearest",
):
    object_mask_imgs = [Image.open(x) for x in mask_paths]
    object_mask_tensor = (
        torch.stack([pil_to_tensor(x) for x in object_mask_imgs], 1).bool().float()
    )
    if as_bbox:
        obj_mask = object_mask_tensor[0]
        for i in range(len(obj_mask)):
            non_zero_indices = torch.nonzero(obj_mask[i])
            if non_zero_indices.numel() == 0:
                continue
            p = bbox_padding_size
            min_row = max(torch.min(non_zero_indices[:, 0]).item() - p, 0)
            max_row = max(torch.max(non_zero_indices[:, 0]).item() + p, 0)
            min_col = max(torch.min(non_zero_indices[:, 1]).item() - p, 0)
            max_col = max(torch.max(non_zero_indices[:, 1]).item() + p, 0)
            obj_mask[i, min_row:max_row, min_col:max_col] = 1

        object_mask_tensor = obj_mask[None]

    object_mask_latent = torch.nn.functional.interpolate(
        object_mask_tensor[None],
        size=latent_size,
        mode=interpolate_mode,
    )
    object_mask_latent = object_mask_latent > 0.5
    return object_mask_latent.bool().float()


def compute_pairwise_loss(
    orig_x,
    new_x,
    orig_idx,
    new_idx,
    metric="l1",
    reduction="sum",
    end_frame=None,
):
    """
    orig_x, new_x: [B,C,T,H,W]
    """
    if end_frame is not None:
        orig_idx_ = tuple_to_idx_tensor(orig_idx)
        new_idx_ = tuple_to_idx_tensor(new_idx)

        filtered_orig_idx = orig_idx_[orig_idx_[:, 2] < end_frame]
        filtered_new_idx = new_idx_[orig_idx_[:, 2] < end_frame]

        orig_idx = split_idx_tensor_to_tuple(filtered_orig_idx)
        new_idx = split_idx_tensor_to_tuple(filtered_new_idx)
    selected_orig_x = orig_x[orig_idx].view(-1)
    selected_new_x = new_x[new_idx].view(-1)

    if metric == "l1":
        loss = F.l1_loss(selected_orig_x, selected_new_x, reduction=reduction)
    elif metric == "l2":
        loss = F.mse_loss(selected_orig_x, selected_new_x, reduction=reduction)
    elif metric == "norm":
        loss = torch.norm(selected_orig_x - selected_new_x)
    return loss


def compute_pairwise_loss_diffhandles(
    orig_x,
    new_x,
    orig_idx,
    new_idx,
    patch_size=1,
    random_dp=0,
):
    """
    orig_x, new_x: [B,C,T,H,W]
    """
    if random_dp > 0:
        N = len(orig_idx)
        rid = np.arange(N)
        np.random.shuffle(rid)
        K = int(N * (1 - random_dp))
        rid = rid[:K]

        orig_idx = orig_idx[-3:]
        new_idx = new_idx[-3:]

        orig_idx = tuple_to_idx_tensor(orig_idx)[rid]
        new_idx = tuple_to_idx_tensor(new_idx)[rid]

        orig_idx = split_idx_tensor_to_tuple(orig_idx)
        new_idx = split_idx_tensor_to_tuple(new_idx)

        orig_idx = get_broadcasted_idx_tuple_v2(orig_idx, 5)
        new_idx = get_broadcasted_idx_tuple_v2(new_idx, 5)


    B, C, T, H, W = orig_x.shape
    weights_1 = torch.zeros(
        (orig_x.shape[-3], orig_x.shape[-2], orig_x.shape[-1]),
        device=orig_x.device,
        dtype=orig_x.dtype,
    )
    weights_2 = torch.zeros(
        (new_x.shape[-3], new_x.shape[-2], new_x.shape[-1]),
        device=new_x.device,
        dtype=new_x.dtype,
    )
    weights_1[orig_idx[-3:]] = 1
    weights_2[new_idx[-3:]] = 1

    pooling = torch.nn.AvgPool3d(
        (1, patch_size, patch_size),
        stride=1,
        padding=(0, patch_size // 2, patch_size // 2),
    )

    feats1_local_avg = pooling(weights_1[None, None] * orig_x)
    feats2_local_avg = pooling(weights_2[None, None] * new_x)

    weights_avg_1 = pooling(weights_1[None, None])
    weights_avg_2 = pooling(weights_2[None, None])

    EPS = 1e-10
    feats1_local_avg = feats1_local_avg / (weights_avg_1 + EPS)
    feats2_local_avg = feats2_local_avg / (weights_avg_2 + EPS)

    # feats1_selected = feats1_local_avg[:, :, orig_idx[-3], orig_idx[-2], orig_idx[-1]]
    # feats2_selected = feats2_local_avg[:, :, new_idx[-3], new_idx[-2], new_idx[-1]]
    # loss = (feats1_selected - feats2_selected).abs()
    loss = (feats1_local_avg[orig_idx] - feats2_local_avg[new_idx]).abs()
    # loss = loss  # average over pixels
    loss = loss.mean()  # average over feature dimensions
    return loss


def compute_local_avg_bg_loss(orig_x, new_x, mask, patch_size=1):
    """
    orig_x, new_x: [B,C,T,H,W]
    mask: [1,1,T,H,W]
    """
    B, C, T, H, W = orig_x.shape
    pooling = torch.nn.AvgPool3d(
        (1, patch_size, patch_size),
        stride=1,
        padding=(0, patch_size // 2, patch_size // 2),
    )

    feats1_local_avg = pooling(mask * orig_x)
    feats2_local_avg = pooling(mask * new_x)

    weights_avg = pooling(mask)

    EPS = 1e-10
    feats1_local_avg = feats1_local_avg / (weights_avg + EPS)
    feats2_local_avg = feats2_local_avg / (weights_avg + EPS)

    loss = (feats1_local_avg - feats2_local_avg).abs() * mask
    loss = loss.reshape(B, C, -1).sum(-1) / mask[-3:].sum()
    loss = loss.mean()
    return loss

def compute_avg_bg_loss(orig_x, new_x, mask):
    B, C, T, H, W = orig_x.shape
    feats1_avg = (orig_x * mask).reshape(B,C,-1).sum(-1) / mask[-3:].sum()
    feats2_avg = (new_x * mask).reshape(B,C,-1).sum(-1) / mask[-3:].sum()

    return (feats1_avg - feats2_avg).abs().mean()

def get_translation_corres(mask, tx, ty, end_frame=None):
    """
    Return:
        orig_h_idx, orig_w_idx, new_h_idx, new_w_idx. They are in the same order.
    """
    B, C, T, H, W = mask.shape
    assert tx <= 1 and ty <= 1, f"Assume tx and ty are 0~1. tx: {tx}, ty: {ty}"
    tx = int(W * tx)
    ty = int(H * ty)

    indices = mask.nonzero()  # Tensor of [num_selected_idx, ndim]
    zeros = torch.zeros_like(indices)
    zeros[..., -2] = ty
    zeros[..., -1] = tx
    new_indices = indices + zeros

    zeros = torch.zeros_like(mask)
    if end_frame is None:
        end_frame = T

    has_corres_indices = (
        (new_indices[:, -1] >= 0).float()
        * (new_indices[:, -1] < W).float()
        * (new_indices[:, -2] >= 0).float()
        * (new_indices[:, -2] < H).float()
        * (new_indices[:, -3] < end_frame).float()
    ).bool()

    indices_selected = indices[has_corres_indices]
    new_indices_selected = new_indices[has_corres_indices]

    indices_selected = split_idx_tensor_to_tuple(indices_selected)
    new_indices_selected = split_idx_tensor_to_tuple(new_indices_selected)

    return indices_selected, new_indices_selected


def split_idx_tensor_to_tuple(nonzero):
    out = []
    for i in range(nonzero.shape[-1]):
        out.append(nonzero[:, i])
    return out


def tuple_to_idx_tensor(tuple_of_tensor):
    return torch.stack(tuple_of_tensor, -1)


def compute_text_feature(text_encoder, prompts):
    text_args = text_encoder.encode(prompts)
    n = len(prompts)
    null_f = text_encoder.null(n)
    text_args["y"] = torch.cat([text_args["y"], null_f], 0)
    return text_args


def guided_denoising_from_traj(
    model,
    vae,
    scheduler,
    z,
    orig_idx_selected,
    new_idx_selected,
    latent_mask=None,
    mask_trans=None,
    src_zts=None,
    text_args=None,
    prompts=None,
    model_args=None,
    device=None,
    progress=True,
    return_traj=False,
    use_cfg2=False,
    save_intermediate=False,
    save_interval=5,
    save_path=None,
    num_frames=None,
    fps=None,
    num_opt_iter=1,
    lr=1e-2,
    bg_lr=1e-2,
    corres_end_frame=None,
    bg_loss_type="local",
    fg_masking_end=0,
    bg_masking_end=9999,
    weight_scheduling=None,
    guidance_type: List[str] = ["feature"],
    src_feats_list=None,
    fg_loss_feat_keys=None,
    bg_loss_feat_keys=None,
    sequential_update=False,  # if True, use different input for losses and denoising
    use_src_z0_only=False,  # if True, when applying bg mask, bg region is from add_noise(z0)
    fg_spt_weight=1,
    bg_spt_weight=1,
    fg_tmp_weight=1,
    bg_tmp_weight=1,
    grad_clamp=-1,
    guidance_end=9999,
    inverted=False,
    fg_patch_size=1,
    bg_patch_size=1,
    fg_grad_masking=0,
    bg_grad_masking=0,
    corres_random_dp=0.0,
    use_sds=False,
    use_null_for_orig=False,
    use_fg_attn_map=False,
    bg_scheduling=0, # after bg_scheduling step, local -> global
    uncond_embeddings_list=None,
):
    save_path = str(save_path)
    inter_save_dir = Path(save_path.replace(".mp4", "").replace(".png", ""))
    inter_save_dir.mkdir(exist_ok=True, parents=True)

    model_args["store_features"] = True
    model_args["loss_feat_keys"] = loss_feat_keys = list(set(fg_loss_feat_keys).union(set(bg_loss_feat_keys)))

    cfg_scale = scheduler.cfg_scale
    """
    text feature should be precomputed outside the function.
    """
    
    if uncond_embeddings_list is not None:
        timesteps = np.linspace(0, scheduler.num_timesteps -1, scheduler.num_sampling_steps).round()[::-1].copy().astype(np.int64).tolist()
        timesteps = [torch.tensor([t] * z.shape[0], device=device) for t in timesteps]
        if scheduler.use_timestep_transform:
            timesteps = [
                timestep_transform(t, model_args, num_timesteps=scheduler.num_timesteps)
                for t in timesteps
            ]
    else:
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

    traj = dict(zts=[], z0s=[])
    traj["zts"].append(z)

    pbar = tqdm(timesteps) if progress else timesteps
    N = len(pbar)

    orig_obj_mask = latent_mask[:, 0:1].to(z.device)
    assert mask_trans is not None
    if mask_trans is None:
        mask_trans = torch.zeros_like(orig_obj_mask)
        mask_trans[new_idx_selected] = 1
        fg_mask = orig_obj_mask.clone()
        fg_mask[new_idx_selected] = 1
    else:
        mask_trans = mask_trans.to(z.device)
        fg_mask = ((orig_obj_mask + mask_trans) > 0).float()

    if weight_scheduling is None:
        step_weights = [1] * N
    elif weight_scheduling == "linear_decrease":
        step_weights = [(1 - i / N * 0.5) for i in range(N)]
    elif weight_scheduling == "linear_increase":
        step_weights = [i / N for i in range(N)]
    elif weight_scheduling == "quaric_decrease":
        step_weights = [(1 - 0.5 * ((i / N) ** 2)) for i in range(N)]
    elif weight_scheduling == "half":
        step_weights = [1 if i < N // 2 else 0.0 for i in range(N)]
    elif weight_scheduling == "zigzag":
        step_weights = [1 if i % 2 == 0 else 0.3 for i in range(N)]
    
    if "warped" in guidance_type:
        if "warped_latent" == guidance_type:
            src_z = src_zts[-1][None].to(z)
            src_z[new_idx_selected] = src_z[orig_idx_selected] 
            if return_traj:
                traj = {"zts": [src_z]}
                return traj
            else:
                return src_z
            
        # elif "warped_feature" == guidance_type:
        #     src_z = src_zts[-1][None].to(z)
        #     with torch.no_grad():
        #         src_z_in = torch.cat([src_z] * 2, 0)
        #         t_in = torch.cat([t, t], 0)
    else:
        cond_emb = model_args["y"].chunk(2)[0].squeeze() # [300, 4096]
        for i, t in enumerate(pbar):
            if uncond_embeddings_list is not None:
                uncond_emb = uncond_embeddings_list[i].squeeze() # [300, 4096]
                uncond_emb = uncond_emb.to(cond_emb)
                context = torch.stack([cond_emb, uncond_emb], 0) # [2,300,4096]
                model_args["y"] = context

            ti = timesteps[i][:, None, None, None, None] / scheduler.num_timesteps
            ti_1 = (
                timesteps[i + 1][:, None, None, None, None] / scheduler.num_timesteps
                if i < len(timesteps) - 1
                else 0
            )

            if src_zts is not None and latent_mask is not None:
                src_z = src_zts[i][None].to(z).requires_grad_(False)
                if src_feats_list is None:
                    with torch.no_grad():
                        src_z_in = torch.cat([src_z] * 2, 0)
                        t_in = torch.cat([t, t], 0)
                        _ = model(src_z_in, t_in, **model_args).chunk(2, dim=1)[0]
                        src_feats = model.xs
                        for k, v in src_feats.items():
                            src_feats[k] = v.detach().cpu()
                            del v
                else:
                    src_feats = src_feats_list[i]

                ## Clean GPU
                del src_z_in
                del t_in
                sysutil.clean_gpu()

            if i < fg_masking_end:
                src_z = src_zts[i][None].to(z)
                z[new_idx_selected] = src_z[orig_idx_selected]

            # Energy-based gradient
            T, H, W = z.shape[2:]
            t_in = torch.cat([t, t], 0)
            if i < guidance_end and (i >= fg_masking_end or i >= bg_masking_end):
                z = z.detach().requires_grad_(True)
                z_in = torch.cat([z, z], 0)
                pred = model(z_in, t_in, **model_args).chunk(2, dim=1)[0]
            else:
                with torch.no_grad():
                    z_in = torch.cat([z, z], 0)
                    pred = model(z_in, t_in, **model_args).chunk(2, dim=1)[0]
            pred_cond, pred_uncond = pred.chunk(2, dim=0)
            v_pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)

            if i < guidance_end and (i >= fg_masking_end or i >= bg_masking_end):
                fg_loss = 0
                bg_loss = 0
                fg_cnt = 0
                bg_cnt = 0
                feats = model.xs
                for k in loss_feat_keys:
                    if "temporal" in k:
                        fg_loss_w = fg_tmp_weight
                        bg_loss_w = bg_tmp_weight
                    else:
                        fg_loss_w = fg_spt_weight
                        bg_loss_w = bg_spt_weight
                    f = feats[k]
                    src_f = src_feats[k].to(f)
                    src_f_resized = reshape_and_resize_feature(src_f, T, H, W)
                    f_resized = reshape_and_resize_feature(f, T, H, W)
                    
                    # Foreground loss
                    if k in fg_loss_feat_keys:
                        if i >= fg_masking_end:
                            # fg_loss += fg_loss_w * compute_pairwise_loss(
                            fg_loss += fg_loss_w * compute_pairwise_loss_diffhandles(
                                src_f_resized,
                                f_resized,
                                orig_idx_selected,
                                new_idx_selected,
                                patch_size=fg_patch_size,
                                random_dp=corres_random_dp,
                            )
                            if fg_loss_w != 0:
                                fg_cnt += 1

                    # Background loss
                    if k in bg_loss_feat_keys:
                        if i >= bg_masking_end:
                            if bg_scheduling:
                                if i < bg_scheduling:
                                    bg_loss += bg_loss_w * compute_local_avg_bg_loss(
                                        src_f_resized,
                                        f_resized,
                                        (1 - fg_mask),
                                        patch_size=bg_patch_size
                                    )
                                else:
                                    bg_loss += bg_loss_w * compute_avg_bg_loss(
                                        src_f_resized,
                                        f_resized,
                                        (1 - fg_mask),
                                    )
                            else:
                                if bg_loss_type == "local":
                                    bg_loss += bg_loss_w * compute_local_avg_bg_loss(
                                        src_f_resized,
                                        f_resized,
                                        (1 - fg_mask),
                                        patch_size=bg_patch_size,
                                    )
                                elif bg_loss_type == "global":
                                    bg_loss += bg_loss_w * compute_avg_bg_loss(
                                        src_f_resized,
                                        f_resized,
                                        (1 - fg_mask),
                                    )
                                else:
                                    raise ValueError
                            if bg_loss_w != 0:
                                bg_cnt += 1

                fg_loss = fg_loss / fg_cnt if fg_cnt != 0 else 0
                bg_loss = bg_loss / bg_cnt if bg_cnt != 0 else 0

                fg_loss = fg_loss * lr * step_weights[i]
                bg_loss = bg_loss * bg_lr * step_weights[i]
                # fg_grad = grad(fg_loss, z, retain_graph=True)[0]
                # fg_grad = fg_grad * new_obj_mask
                # bg_grad = grad(bg_loss, z)[0] * (1 - fg_mask)
                # energy_grad = fg_grad + bg_grad

                # ## Duplication loss
                # new_v = (z * orig_obj_mask).sum() / orig_obj_mask.sum()
                # ori_v = (src_z * orig_obj_mask).sum() / orig_obj_mask.sum()
                # dupl_loss = torch.exp(-(new_v - ori_v).abs()) * 10

                loss = fg_loss + bg_loss
                if loss != 0:
                    if fg_grad_masking or bg_grad_masking:
                        """ fg and bg grad separately """
                        if bg_loss != 0:
                            bg_grad = grad(bg_loss, z, retain_graph=True)[0]
                            if bg_grad_masking:
                                bg_grad = bg_grad * (1 - fg_mask)
                        else:
                            bg_grad = 0
                        sysutil.clean_gpu()
                        if fg_loss != 0:
                            fg_grad = grad(fg_loss, z)[0]
                            if fg_grad_masking:
                                fg_grad = fg_grad * fg_mask
                        else:
                            fg_grad = 0
                        energy_grad = fg_grad + bg_grad
                        """ ######################### """
                    else:
                        """ original gradient computation method """
                        energy_grad = grad(loss, z)[0]
                        """ #################################### """
                    if grad_clamp > 0:
                        energy_grad = energy_grad.clamp(-grad_clamp, grad_clamp)

                    fg_attn_map = extract_fg_attn_map(feats, mask_trans)
                    if use_fg_attn_map:
                        fg_attn_map_normalized = (fg_attn_map - fg_attn_map.min()) / (fg_attn_map.max() - fg_attn_map.min() + 1e-8)
                        energy_grad = energy_grad * fg_attn_map_normalized
                
                    z_updated = z - energy_grad
                    pbar.set_description(
                            f"fg: {fg_loss:.2f} bg: {bg_loss:.2f} g_max: {abs(energy_grad).max():.4f} g_avg: {abs(energy_grad).mean():.4f}"
                    )
                    loss = None
                    del energy_grad
                    del pred_cond
                    # del pred_uncond
                    del z_in
                    sysutil.clean_gpu()
                else:
                    z_updated = z.detach()
                    pbar.set_description(f"[*] NO GRAD fg: {fg_loss:.2f} bg: {bg_loss:.2f}")

                if sequential_update:
                    # recompute score function with manipulated latent
                    z = z_updated
                    # one-step denoising
                    z = z.detach().requires_grad_(False)
                    z_in = torch.cat([z, z], 0)
                    t_in = torch.cat([t, t], 0)
                    with torch.no_grad():
                        pred = model(z_in, t_in, **model_args).chunk(2, dim=1)[0]

                    pred_cond, pred_uncond = pred.chunk(2, dim=0)
                    v_pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
            else:
                z_updated = z.clone().detach().requires_grad_(False)

            ### orig region: null condition ###
            if use_null_for_orig:
                v_pred = v_pred * (1 - orig_obj_mask) + pred_uncond * orig_obj_mask
            # v_pred = v_pred * fg_mask + pred_uncond * (1 - fg_mask)

            # compute tweedie's
            z0_pred = z_updated + v_pred * ti

            """ SDS """
            if use_sds:
                if i > 6:
                    z0_pred = z0_pred.detach().requires_grad_(True)
                    optimizer = torch.optim.Adam([z0_pred], lr=1e-3)
                    for _ in range(3):
                        optimizer.zero_grad()
                        noise = torch.randn_like(z0_pred)
                        _zt = scheduler.scheduler.add_noise(z0_pred, noise, t)
                        _zt_in = torch.cat([_zt]*2, 0)
                        model_out = model(_zt_in, t_in, **model_args).chunk(2, dim=1)[0]
                        _pred_cond, _pred_uncond = model_out.chunk(2, dim=0)
                        _v_pred = _pred_uncond + cfg_scale * (_pred_cond - _pred_uncond)
                        _v_gt = (z0_pred - noise)
                        sds_grad = (_v_pred - _v_gt)
                        target = (z0_pred - sds_grad).detach()
                        loss = 0.5 * F.mse_loss(z0_pred, target)
                        
                        print(f"sds loss: {loss.item()}")
                        loss.backward()
                        optimizer.step()

                    z0_pred = z0_pred.clone().detach().requires_grad_(False)

            # forward pass (here, we use uncond_pred)
            if use_cfg2:
                z_updated = z0_pred - pred_uncond * ti_1
            else:
                z_updated = z0_pred - v_pred * ti_1

            if i < bg_masking_end:
                if use_src_z0_only:
                    rnd_noise = torch.randn_like(z)
                    src_z_next = ti_1 * src_zts[-1][None].to(z) + (1 - ti_1) * rnd_noise
                else:
                    src_z_next = src_zts[i + 1][None].to(z)
                z_updated = z_updated * fg_mask + (1 - fg_mask) * src_z_next

            z = z_updated.detach()
            traj["zts"].append(z.detach().cpu())
            traj["z0s"].append(z0_pred.detach().cpu())

            del z_updated
            del v_pred
            sysutil.clean_gpu()
            
            # save intermediate results
            if save_intermediate and ((i+1) % save_interval) == 0 and i != len(timesteps) - 1:
                if inverted:
                    inter_save_path = str(
                        inter_save_dir / f"t={t[0].item():.1f}_inverted_tweedie"
                    )
                else:
                    inter_save_path = str(inter_save_dir / f"t={t[0].item():.1f}_tweedie")
                with torch.no_grad():
                    x0 = vae.decode(
                        z0_pred.to(vae.device, vae.dtype), num_frames=num_frames
                    )
                    save_sample(
                        x0[0],
                        fps=fps,
                        save_path=inter_save_path,
                    )
                    del x0
                    del z0_pred
                    sysutil.clean_gpu()
                
                try:
                    # visualize attention maps
                    # fg_attn_map_all_layers = []
                    # for mi in range(28):
                    #     q = feats[f"spatial_block_query_{mi}"].detach().cpu()
                    #     k = feats[f"spatial_block_key_{mi}"].detach().cpu()
                    #     B, N, C = q.shape
                    #     q = q.reshape(B,T,H//2*W//2,C)
                    #     k = k.reshape(B,T,H//2*W//2,C)
                    #     attn_map = torch.einsum("btnc,btmc->btnm", q, k) # [B,T,H*W/4,H*W/4]
                    #     # [B,T,N,N]
                        
                    #     fg_attn_mask = mask_trans.reshape(1, T, H, W)  # [1,1,T,H,W] -> [1,1*T,H,W]
                    #     fg_attn_mask = torch.nn.functional.interpolate(fg_attn_mask, size=(H//2, W//2)) # [1,T,H/2,W/2]
                    #     fg_attn_mask = (fg_attn_mask > 0.5).to(attn_map)
                    #     fg_attn_mask = fg_attn_mask.reshape(1,T,H*W//4, 1) #[B,T,N,1]

                    #     fg_attn_map = (attn_map * fg_attn_mask).sum(2) / (fg_attn_mask.sum(2)+1e-8) # [B,T,N]
                    #     fg_attn_map = fg_attn_map.mean(0) # [T,N]
                    #     fg_attn_map = fg_attn_map.reshape(T, H//2, W//2).float().numpy()
                    #     fg_attn_map_all_layers.append(fg_attn_map)

                    # fg_attn_map_all_layers = np.stack(fg_attn_map_all_layers, 0).mean(0)
                    # fg_attn_vis = []
                    fg_attn_pil = []
                    fg_attn_map_vis = fg_attn_map.detach().float().cpu().numpy()[0,0] #[T,H,W]
                    for _ti in range(T):
                        _fg_attn_map = fg_attn_map_vis[_ti]
                        _fg_attn_map = (_fg_attn_map - _fg_attn_map.min()) / (_fg_attn_map.max() - _fg_attn_map.min())
                        _fg_attn_rgb = cmap(_fg_attn_map)
                        _fg_attn_rgb = (_fg_attn_rgb * 255).astype(np.uint8)
                        _fg_attn_rgb = Image.fromarray(_fg_attn_rgb).resize((320,320), Image.NEAREST)
                        fg_attn_pil.append(_fg_attn_rgb)
                    imageutil.images2mp4(fg_attn_pil, str(inter_save_dir / f"fg_attn-i={i}.mp4"))
                except Exception as e:
                    print(e)
                    traceback.print_exc()
                    



        if return_traj:
            return traj
        else:
            return z


def denoising(
    model,
    text_encoder,
    scheduler,
    z=None,
    latent_mask=None,
    src_z=None,
    prompts: List[str] = None,
    model_args: Dict = None,
    device=None,
    progress=True,
    return_traj=False,
    use_cfg2=False,
):
    cfg_scale = scheduler.cfg_scale
    n = len(prompts)

    text_args = text_encoder.encode(prompts)  # {"y", "mask"}
    null_f = text_encoder.null(n)
    text_args["y"] = torch.cat([text_args["y"], null_f], 0)
    model_args.update(text_args)

    zs = []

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

    zs.append(z)

    pbar = tqdm(timesteps) if progress else timesteps
    for i, t in enumerate(pbar):
        if src_z is not None and latent_mask is not None:
            src_zt = scheduler.scheduler.add_noise(src_z, torch.randn_like(src_z), t)
            z = latent_mask * z + (1 - latent_mask) * src_zt

        z_in = torch.cat([z, z], 0)
        t = torch.cat([t, t], 0)
        pred = model(z_in, t, **model_args).chunk(2, dim=1)[0]
        pred_cond, pred_uncond = pred.chunk(2, dim=0)

        v_pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)

        ti = timesteps[i][:, None, None, None, None] / scheduler.num_timesteps
        ti_1 = (
            timesteps[i + 1][:, None, None, None, None] / scheduler.num_timesteps
            if i < len(timesteps) - 1
            else 0
        )

        # compute tweedie's
        z0_pred = z + v_pred * ti

        # forward pass (here, we use uncond_pred)
        if use_cfg2:
            z = z0_pred - pred_uncond * ti_1
        else:
            z = z0_pred - v_pred * ti_1

        zs.append(z)

    if return_traj:
        return zs
    else:
        return z


def inversion(
    model,
    text_encoder,
    scheduler,
    z=None,
    prompts: List[str] = None,
    model_args: Dict = None,
    device=None,
    progress=True,
    return_traj=False,
    use_cfg2=False,
):
    cfg_scale = scheduler.cfg_scale
    n = len(prompts)

    text_args = text_encoder.encode(prompts)  # {"y", "mask"}
    null_f = text_encoder.null(n)
    text_args["y"] = torch.cat([text_args["y"], null_f], 0)
    model_args.update(text_args)

    zs = []

    timesteps = [
        (i / scheduler.num_sampling_steps) * scheduler.num_timesteps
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
    """
    Juil: commenting out the lines below gives better results.
    """
    # timesteps = [
    #     x - scheduler.num_timesteps / scheduler.num_sampling_steps for x in timesteps
    # ]

    pbar = tqdm(timesteps) if progress else timesteps

    zs.append(z)

    for i, t in enumerate(pbar):
        z_in = torch.cat([z, z], 0)
        t = torch.cat([t, t], 0)
        pred = model(z_in, t, **model_args).chunk(2, dim=1)[0]
        pred_cond, pred_uncond = pred.chunk(2, dim=0)

        v_pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)

        ti = timesteps[i][:, None, None, None, None] / scheduler.num_timesteps
        ti_1 = (
            timesteps[i + 1][:, None, None, None, None] / scheduler.num_timesteps
            if i < len(timesteps) - 1
            else torch.ones_like(ti)
        )

        # compute tweedie's
        if use_cfg2:
            z0_pred = z + pred_uncond * ti
        else:
            z0_pred = z + v_pred * ti

        # forward pass
        z = z0_pred - v_pred * ti_1

        zs.append(z)

    if return_traj:
        return zs
    else:
        return z

@torch.no_grad()
def extract_fg_attn_map(feats, mask):
    _, _, T, H, W = mask.shape
    fg_attn_mask = mask.reshape(1,T,H,W)
    fg_attn_mask = torch.nn.functional.interpolate(fg_attn_mask, size=(H//2, W//2))
    fg_attn_mask = (fg_attn_mask > 0.5)
    fg_attn_mask = fg_attn_mask.reshape(1,T,H*W//4,1)
    
    fg_attn_map_all_layers = []
    for mi in range(28):
        if not f"spatial_block_query_{mi}" in feats.keys():
            continue
        if not f"spatial_block_key_{mi}" in feats.keys():
            continue
        q = feats[f"spatial_block_query_{mi}"]
        k = feats[f"spatial_block_key_{mi}"]
        
        B, N, C = q.shape
        q = q.reshape(B, T, H * W // 4, C)
        k = k.reshape(B, T, H * W // 4, C)
        attn_map = torch.einsum("btnc,btmc->btnm", q, k)

        fg_attn_map = (attn_map * fg_attn_mask).sum(2) / (fg_attn_mask.sum(2) + 1e-8)
        fg_attn_map = fg_attn_map.mean(0)
        fg_attn_map = fg_attn_map.reshape(T, H//2, W//2)
        
        fg_attn_map_all_layers.append(fg_attn_map)
    fg_attn_map = torch.stack(fg_attn_map_all_layers, 0).mean(0) #[T,H//2,W//2]
    fg_attn_map = torch.nn.functional.interpolate(fg_attn_map[None], size=(H,W))[None] # [1,1,T,H,W]
    return fg_attn_map
