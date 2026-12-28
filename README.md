<div align="center">

# VideoHandles

### Editing 3D Object Compositions in Videos Using Video Generative Priors

[Juil Koo](https://63days.github.io) · Paul Guerrero · Chun-Hao Paul Huang · Duygu Ceylan · Minhyuk Sung

**CVPR 2025**

[![Paper](https://img.shields.io/badge/arXiv-2503.01107-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.01107)
[![Project page](https://img.shields.io/badge/Project-Page-2f80ed)](https://videohandles.github.io)
[![Model](https://img.shields.io/badge/Model-Wan%202.2%20T2V--A14B-3aa65b)](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers)

</div>

VideoHandles moves or rotates an object inside a generated video. The object is edited in
3D, so it keeps its place in the scene while the camera moves. It needs no training: the
video model's own features guide the edit.

> **This release runs on Wan 2.2.** The results in the paper were made with older video
> models such as Open-Sora, which are not part of this release. Expect results that look
> different from the paper, and do not use this code to reproduce its reported numbers.

## Results

<table>
  <tr>
    <th width="50%">Source video and planned move</th>
    <th width="50%">Edited video</th>
  </tr>
  <tr><td colspan="2" align="center"><b>Rotate 30°</b><br><a href="assets/scooter.mp4"><img src="assets/scooter.webp" alt="scooter: rotate 30°" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><b>Rotate 35° and move right</b><br><a href="assets/chest.mp4"><img src="assets/chest.webp" alt="chest: rotate 35° and move right" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><b>Rotate 25° and move right</b><br><a href="assets/van.mp4"><img src="assets/van.webp" alt="van: rotate 25° and move right" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><b>Rotate 30° and move right</b><br><a href="assets/pumpkin.mp4"><img src="assets/pumpkin.webp" alt="pumpkin: rotate 30° and move right" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><b>Move right</b><br><a href="assets/tent.mp4"><img src="assets/tent.webp" alt="tent: move right" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><b>Move right</b><br><a href="assets/teapot.mp4"><img src="assets/teapot.webp" alt="teapot: move right" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><b>Move right</b><br><a href="assets/chess.mp4"><img src="assets/chess.webp" alt="chess: move right" width="100%"></a></td></tr>
</table>

The dashed white box marks the object's old pose and the green box its new one. The first
frame is held while the box moves: a copy of the object slides along with it, and a rotation is
shown by the box alone. Click a clip to open it as an mp4.

All clips were generated and edited with Wan 2.2 T2V-A14B at 832x480 and 81 frames, with source
and edit seeds fixed (42 and 0), and picked from a larger set. The prompts and edits are in
[`examples/`](examples). The runs used the fp16 weights repackaged by Comfy-Org.

### Limitations

A new object can appear where the original one stood, which
another `--seed` or a more precise `--bg_prompt` does not always fix; the pumpkin above leaves
a dark table behind. Fine details such as printed panels can change, and so can the background
right behind the object. Rotations beyond about 40° were not tested with this model.

## Installation

```bash
git clone https://github.com/KAIST-Visual-AI-Group/VideoHandles.git
cd VideoHandles
bash install.sh
conda activate videohandles_wan
```

This creates a Python 3.10 environment with PyTorch 2.7.1 (CUDA 12.8) and clones the 3D
models into `third_party/`. The weights download on first use, except for VGGT-Ω:

| Model | Weights | Licence of the weights |
|---|---|---|
| Wan 2.2 T2V-A14B | [`Wan-AI/Wan2.2-T2V-A14B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) (automatic, about 126 GB for the two transformers) | Apache 2.0 |
| Depth Anything 3 | [`depth-anything/DA3-GIANT-1.1`](https://huggingface.co/depth-anything/DA3-GIANT-1.1) (automatic) | **CC BY-NC 4.0, non-commercial** |
| | [`depth-anything/DA3-BASE`](https://huggingface.co/depth-anything/DA3-BASE), smaller | Apache 2.0 |
| VGGT-Ω (optional) | request access at [facebookresearch/vggt-omega](https://github.com/facebookresearch/vggt-omega), then pass `--vggt_ckpt` | **FAIR Noncommercial** |

Measured on one RTX PRO 6000 (96 GB): generating a clip takes about 10 minutes and 30 GB of
GPU memory, an edit about 21 minutes and 60 GB.

## Usage

```bash
export PYTHONPATH=.:third_party/Depth-Anything-3/src:third_party/vggt-omega
```

**1. Generate a source video.** This also saves the denoising trajectory that the edit needs.

```bash
python generate_video_wan.py --name bench --prompt "A single wooden park bench stands on a wide green lawn, left of the center, with tall trees far in the background. The camera tracks sideways to the right."
```

**2. Segment the object** by name, with Grounding DINO and SAM 2.

```bash
python preprocessing/segment_object_wan.py --dir data/wan/bench --object "wooden bench"
```

**3. Reconstruct the scene.** Add `--model vggt_omega` to switch from Depth Anything 3.

```bash
python preprocessing/reconstruct_wan.py --dir data/wan/bench
```

**4. Edit.** Check the planned position first with `--layout_only`, which takes seconds.

```bash
python inference/edit_video_wan.py --dir data/wan/bench --tag right --tx 0.25 \
    --bg_prompt "An empty wide green lawn with short grass, tall trees far in the background."
```

To repeat the examples above, run step 1 with `--prompt_file examples/prompts.json`, steps 2
and 3 for each clip with the `object` name given there, and step 4 with `--jobs examples/edits.json`.

The result is in `outputs/wan/bench_right/`: `video.mp4`, `source_move.mp4`,
`side_by_side.mp4`, `layout.jpg` and `meta.json` with every setting.

| Argument | Default | Meaning |
|---|---|---|
| `--tx --ty --tz` | 0 | Move right, up and away from the camera. 1.0 is the frame width at the object's depth, so `--tx 0.25` is a quarter of the frame |
| `--rot_axis --rot_angle` | `0 1 0`, 0 | Rotation about the object's centre, in degrees |
| `--bg_prompt` | empty | What should appear where the object was. Set it if something unwanted shows up there |
| `--lr` | 0.05 | Strength of the guidance. Too high gives glowing or discoloured objects |
| `--fg_warp_end` | 3 | Steps that start from the moved source latent. 12 keeps the object's details better when it is moved without rotation |
| `--vacated_fill_end` | 15 | Steps in which the object's old place starts from its surroundings. 0 starts from noise and more often leaves a new object there |
| `--guidance_end` | 25 | Number of guided steps, out of 40 |
| `--layers` | `8 12 16 20` | Attention blocks whose features are matched |
| `--mask_dilation` | 2 | Margin around the edited area, in latent pixels |
| `--seed` | 0 | Noise in the edited area |

### Differences from the paper

The algorithm is the same: source features are moved along 3D correspondences and the
latent is optimised to match them. Wan needed these changes:

- Queries, keys and values come from four of Wan's joint space-time attention blocks. The
  paper used the spatial attention blocks of Open-Sora.
- The gradient is normalised and applied only around the object's new place.
- The object's old place starts from a smooth blend of its surroundings and can follow a short
  background prompt instead of an empty one.
- When an object is rotated, the model paints the sides that the source video never showed.
- The scene is reconstructed with a newer model than the paper's DUSt3R.
- Depth at the object's outline is cleaned before the object is moved.

## Citation

```bibtex
@inproceedings{koo2025videohandles,
  title     = {VideoHandles: Editing 3D Object Compositions in Videos Using Video Generative Priors},
  author    = {Koo, Juil and Guerrero, Paul and Huang, Chun-Hao Paul and Ceylan, Duygu and Sung, Minhyuk},
  booktitle = {CVPR},
  year      = {2025}
}
```

## Acknowledgements

[Wan](https://github.com/Wan-Video/Wan2.2), [Diffusers](https://github.com/huggingface/diffusers),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3),
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega),
[SAM 2](https://github.com/facebookresearch/sam2),
and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO).
