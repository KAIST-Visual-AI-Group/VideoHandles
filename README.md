# VideoHandles: Editing 3D Object Compositions in Videos Using Video Generative Priors

Official implementation of **VideoHandles**, a method for editing 3D object
compositions in videos by leveraging video diffusion model priors and 3D scene
reconstruction.

> **VideoHandles: Editing 3D Object Compositions in Videos Using Video Generative Priors**
> [Paper] | [Project Page]

---

## Overview

VideoHandles lets you translate or rotate an object inside a generated video
while preserving temporal consistency and background coherence.

**Pipeline**

```
1. Generate video       (Open-Sora)
       ↓
2. Extract frames
       ↓
3. Segment target object   (Lang-SAM)
       ↓
4. Reconstruct 3-D scene   (DUSt3R)
       ↓  ← 2-D mask projected to 3-D point cloud
5. Edit video              (VideoHandles – guided_denoising_from_traj)
       ↑  ← 3-D features transformed & projected back to 2-D
```

### Core algorithm

`videohandles/denoising_functions.py` → `guided_denoising_from_traj()`

At each denoising step:
1. Extract spatial/temporal attention features (Q, K, V) from the source video
   latents.
2. Compute 3-D correspondences between source and target positions using the
   DUSt3R point cloud and camera parameters.
3. Transfer the features along the 3-D correspondences to their new 2-D
   projected positions.
4. Optimise the noisy latent so its features match the transferred features
   (foreground) while preserving the background.

---

## Installation

### Option A — one-shot script (recommended)

```bash
bash install.sh
conda activate videohandles
```

This creates the conda environment, installs all dependencies, patches Open-Sora
(see below), and installs DUSt3R and Lang-SAM.

### Option B — manual steps

#### 1. Create the conda environment

```bash
conda env create -f environment.yml
conda activate videohandles
```

#### 2. Install PyTorch with CUDA 12.1

```bash
pip install torch==2.3.0 torchvision==0.18.0 xformers==0.0.26.post1 \
    --index-url https://download.pytorch.org/whl/cu121
```

#### 3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

#### 4. Install and patch Open-Sora

VideoHandles requires Open-Sora's STDiT3 model to expose intermediate Q/K/V
attention features for the guidance loss.  Two files are patched automatically
by `install.sh`; if you install manually, copy them yourself:

```bash
pip install "git+https://github.com/hpcai-tech/Open-Sora.git"

# Find where opensora was installed, then overwrite the two modified files:
OPENSORA_PKG=$(python -c "import opensora, os; print(os.path.dirname(opensora.__file__))")
cp opensora_patch/models/stdit/stdit3.py  "$OPENSORA_PKG/models/stdit/stdit3.py"
cp opensora_patch/models/layers/blocks.py "$OPENSORA_PKG/models/layers/blocks.py"
```

#### 5. Install DUSt3R and Lang-SAM

```bash
pip install "git+https://github.com/naver/dust3r.git"
pip install "git+https://github.com/luca-medeiros/lang-segment-anything.git" \
            "git+https://github.com/63days/jutils.git"
```

> **Note on `flash-attn`:** For best performance, also install Flash Attention:
> ```bash
> pip install flash-attn==2.6.3 --no-build-isolation
> ```

### Download model checkpoints

| Model | Download |
|-------|----------|
| Open-Sora STDiT-v3 | Auto-downloaded from HuggingFace (`hpcai-tech/OpenSora-STDiT-v3`) |
| Open-Sora VAE v1.2 | Auto-downloaded from HuggingFace (`hpcai-tech/OpenSora-VAE-v1.2`) |
| DUSt3R ViT-L / 512-dpt | [Download](https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth) → `./checkpoints/` |

---

## Usage

Run the five pipeline steps below. Each step has a convenience shell script
in `scripts/`.

### Step 1 – Generate a source video

```bash
bash scripts/step1_generate_video.sh
```

This calls `generate_video.py`, which runs the Open-Sora denoising loop and
saves:

```
data/output_videos/sample_0000/
├── video.mp4   – decoded video
└── zs.pt       – latent trajectory [z_T, …, z_0] required by VideoHandles
```

Edit `PROMPT` and other variables at the top of `scripts/step1_generate_video.sh`
to match your scene.  You can also call the script directly:

```bash
python generate_video.py \
    --prompt "A person playing pool" \
    --save_dir ./data/output_videos \
    --resolution 240p --aspect_ratio 1:1 --num_frames 2s \
    --dit_path hpcai-tech/OpenSora-STDiT-v3 \
    --vae_path hpcai-tech/OpenSora-VAE-v1.2
```

### Step 2 – Extract frames

```bash
bash scripts/step2_extract_frames.sh <path/to/video.mp4> <num_frames>
```

Frames are saved to `<video_name>/frame=XXXX.png`.

### Step 3 – Segment the target object (Lang-SAM)

```bash
bash scripts/step3_run_sam.sh
```

Masks are saved to `<frame_dir>/sam-masks-<object_name>/`.
Edit `INPUT_DIR` and `OBJECT_NAME` inside the script to match your scene.

Alternatively, call directly:

```bash
python preprocessing/run_sam.py \
    --input_dir ./data/output_videos/sample_0000/video \
    --object_name "pool table"
```

### Step 4 – 3-D reconstruction (DUSt3R)

```bash
bash scripts/step4_run_dust3r.sh
```

Reads frames + SAM masks, runs DUSt3R, and saves a `3d_mask.pkl` file containing:
- `pts3d` – 3-D point positions
- `pts_mask` – binary object membership for each point
- `extrinsics` / `intrinsics` – per-frame camera parameters
- `output_size` – image resolution used for the reconstruction

Alternatively:

```bash
python preprocessing/run_dust3r.py \
    --input_folder ./data/output_videos/sample_0000/video \
    --weights_path ./checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
```

### Step 5 – Edit the video (VideoHandles)

```bash
bash scripts/step5_edit_video.sh
```

Edit `SRC_ZTS_PATH`, `PROMPT`, and the transform variables (`TX`, `TY`, `TZ`,
`ROT_AXIS`, `ROT_ANGLE`) inside the script.

For a direct Python call:

```bash
python inference/edit_video.py \
    --src_zts_path ./data/output_videos/sample_0000/zs.pt \
    --prompt "A person playing pool" \
    --tx 0.3 \
    --output_top_dir ./outputs \
    --tag my_edit \
    --cfg_path configs/inference/sample.py \
    --dit_path hpcai-tech/OpenSora-STDiT-v3 \
    --vae_path hpcai-tech/OpenSora-VAE-v1.2
```

---

## Key arguments for `inference/edit_video.py`

| Argument | Default | Description |
|----------|---------|-------------|
| `--src_zts_path` | – | Path to `zs.pt` (source video latents) |
| `--prompt` | – | Text prompt used to generate the source video |
| `--tx / --ty / --tz` | 0 | Translation in 3-D camera space (positive x = right, y = up, z = forward) |
| `--rot_axis` | `0 1 0` | Rotation axis (unit vector, 3 floats) |
| `--rot_angle` | 0 | Rotation angle in degrees |
| `--lr` | 650 | Foreground feature guidance learning rate |
| `--bg_lr` | 100 | Background feature guidance learning rate |
| `--guidance_end` | 20 | Denoising step at which guidance stops (out of 30) |
| `--feature_block_start_idx` | 0 | First STDiT block index used for background guidance |
| `--feature_block_end_idx` | 14 | Last STDiT block index used for background guidance |
| `--pc_mask_method` | `sam_max_filter` | Point-cloud masking strategy (`sam`, `sam_max_filter`, `bbox`) |
| `--occlusion_aware` | 1 | Enable occlusion-aware correspondence |
| `--gradient_checkpointing` | off | Recompute activations during backward to cut peak VRAM ~30 %; recommended for GPUs ≤ 48 GB |

---

## Repository structure

```
videohandles_release/
├── generate_video.py            # Step 1 – generate video + save zs.pt
├── videohandles/
│   ├── __init__.py
│   └── denoising_functions.py   # Core algorithm: 3-D correspondence
│                                #   + guided_denoising_from_traj()
├── inference/
│   └── edit_video.py            # Step 5 – VideoHandles editing entry point
├── preprocessing/
│   ├── split_video_to_images.py # Step 2 – extract frames from video
│   ├── run_sam.py               # Step 3 – Lang-SAM segmentation
│   └── run_dust3r.py            # Step 4 – DUSt3R 3-D reconstruction
├── opensora_patch/              # Patched Open-Sora files (applied by install.sh)
│   └── models/
│       ├── stdit/stdit3.py      # STDiT3 with Q/K/V feature storage
│       └── layers/blocks.py     # Attention block with feature caching
├── configs/
│   └── inference/
│       └── sample.py            # Open-Sora model config
├── scripts/
│   ├── step1_generate_video.sh
│   ├── step2_extract_frames.sh
│   ├── step3_run_sam.sh
│   ├── step4_run_dust3r.sh
│   └── step5_edit_video.sh
├── install.sh                   # One-shot environment setup
├── environment.yml              # Conda environment spec
└── requirements.txt             # Pip dependencies
```

---

## Citation

If you use VideoHandles in your research, please cite:

```bibtex
@article{videohandles2024,
  title   = {VideoHandles: Editing 3D Object Compositions in Videos Using Video Generative Priors},
  author  = {},
  journal = {},
  year    = {2024}
}
```

---

## Acknowledgements

VideoHandles builds on:
- [Open-Sora](https://github.com/hpcai-tech/Open-Sora) — video generation backbone
- [DUSt3R](https://github.com/naver/dust3r) — 3-D scene reconstruction
- [Lang-SAM](https://github.com/luca-medeiros/lang-segment-anything) — language-guided segmentation
