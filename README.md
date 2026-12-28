<div align="center">

# VideoHandles

### Editing 3D Object Compositions in Videos Using Video Generative Priors

[Juil Koo](https://63days.github.io) ·
[Paul Guerrero](https://paulguerrero.net/) ·
[Chun-Hao Paul Huang](https://paulchhuang.wixsite.com/chhuang) ·
[Duygu Ceylan](https://www.duygu-ceylan.com/) ·
[Minhyuk Sung](https://mhsung.github.io/)

**CVPR 2025**

[![Paper](https://img.shields.io/badge/arXiv-2503.01107-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.01107)
[![Project page](https://img.shields.io/badge/Project-Page-2f80ed)](https://videohandles.github.io)
[![Model](https://img.shields.io/badge/Model-Wan%202.2%20T2V--A14B-3aa65b)](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers)

<img src="assets/teaser.webp" alt="Input videos with the planned move and edited videos" width="80%">

<sub>Results from the paper. Top: input video, bottom: edited video.</sub>

</div>

**TL;DR** VideoHandles applies a 3D transform to an object in a video, with no training.

> This release uses the recent video model [**Wan 2.2**](https://github.com/Wan-Video/Wan2.2) and 3D
> reconstruction model [**Depth Anything 3**](https://github.com/ByteDance-Seed/Depth-Anything-3), unlike the
> official version in the paper, which uses [Open-Sora 1.2](https://github.com/hpcaitech/Open-Sora/tree/v1.2.0)
> and [DUSt3R](https://github.com/naver/dust3r).

## Results

<table>
  <tr>
    <th width="50%">Source video and planned move</th>
    <th width="50%">Edited video</th>
  </tr>
  <tr><td colspan="2" align="center"><a href="assets/chest.mp4"><img src="assets/chest.webp" alt="chest" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><a href="assets/pumpkin.mp4"><img src="assets/pumpkin.webp" alt="pumpkin" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><a href="assets/tent.mp4"><img src="assets/tent.webp" alt="tent" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><a href="assets/teapot.mp4"><img src="assets/teapot.webp" alt="teapot" width="100%"></a></td></tr>
  <tr><td colspan="2" align="center"><a href="assets/scooter.mp4"><img src="assets/scooter.webp" alt="scooter" width="100%"></a></td></tr>
</table>

## Installation

```bash
git clone https://github.com/KAIST-Visual-AI-Group/VideoHandles.git
cd VideoHandles
bash install.sh
conda activate videohandles_wan
```

The model weights (Wan 2.2 T2V-A14B, Depth Anything 3, Grounding DINO and SAM 2) download on
first use. Wan 2.2 alone takes about 126 GB of disk space, and an edit needs about 60 GB of GPU memory.

## Usage

```bash
export PYTHONPATH=.:third_party/Depth-Anything-3/src
```

**1. Generate a source video**

```bash
python generate_video_wan.py --name bench --prompt "A single wooden park bench stands on a wide green lawn, left of the center, with tall trees far in the background. The camera tracks sideways to the right."
```

**2. Segment the object**

```bash
python preprocessing/segment_object_wan.py --dir data/wan/bench --object "wooden bench"
```

**3. Reconstruct the scene**

```bash
python preprocessing/reconstruct_wan.py --dir data/wan/bench
```

**4. Edit**

```bash
python inference/edit_video_wan.py --dir data/wan/bench --tag right --tx 0.25 \
    --bg_prompt "An empty wide green lawn with short grass, tall trees far in the background."
```

The result is saved in `outputs/wan/bench_right/`. Add `--layout_only` to preview the move in seconds.

| Argument | Meaning |
|---|---|
| `--tx --ty --tz` | Move right, up and away from the camera, in frame widths |
| `--rot_axis --rot_angle` | Rotation about the object's centre, in degrees |
| `--bg_prompt` | What should appear where the object was |
| `--fg_warp_end` | Set to 12 to keep more detail when the object is moved without rotation |
| `--seed` | Try another one if the result has artifacts |

The prompts and edits of the examples above are in [`examples/`](examples). Pass them with
`--prompt_file examples/prompts.json` in step 1 and `--jobs examples/edits.json` in step 4.

### Other changes from the paper

- Features come from four of Wan's joint space-time attention blocks instead of spatial attention.
- The gradient is normalised and applied only around the object's new place.
- The object's old place starts from a smooth blend of its surroundings and can follow a background prompt.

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

We would like to thank [Yunhong Min](https://myh4832.github.io/) for his assistance with experiments.

This code builds on [Wan](https://github.com/Wan-Video/Wan2.2), [Diffusers](https://github.com/huggingface/diffusers),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3),
[SAM 2](https://github.com/facebookresearch/sam2),
and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO).
