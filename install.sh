#!/usr/bin/env bash
# VideoHandles — full environment setup
# Run once from the repository root:
#   bash install.sh

set -euo pipefail

ENV_NAME="videohandles"

echo "=== [1/7] Creating conda environment: $ENV_NAME ==="
conda env create -f environment.yml
echo "Conda environment created."

echo "=== [2/7] Installing PyTorch 2.3.0 + CUDA 12.1 ==="
conda run -n "$ENV_NAME" pip install \
    torch==2.3.0 torchvision==0.18.0 xformers==0.0.26.post1 \
    --index-url https://download.pytorch.org/whl/cu121

echo "=== [3/7] Installing base requirements ==="
conda run -n "$ENV_NAME" pip install -r requirements.txt

echo "=== [4/7] Installing Open-Sora (video generation backbone) ==="
conda run -n "$ENV_NAME" pip install \
    "git+https://github.com/hpcai-tech/Open-Sora.git"

echo "=== [5/7] Patching Open-Sora for VideoHandles feature extraction ==="
# Replace the STDiT3 model files with VideoHandles-compatible versions that
# expose intermediate Q/K/V features for the guidance loss.
OPENSORA_PKG=$(conda run -n "$ENV_NAME" python -c \
    "import opensora, os; print(os.path.dirname(opensora.__file__))")
echo "Open-Sora package path: $OPENSORA_PKG"
cp opensora_patch/models/stdit/stdit3.py  "$OPENSORA_PKG/models/stdit/stdit3.py"
cp opensora_patch/models/layers/blocks.py "$OPENSORA_PKG/models/layers/blocks.py"
echo "Patch applied."

echo "=== [6/7] Installing DUSt3R (3-D reconstruction) ==="
conda run -n "$ENV_NAME" pip install \
    "git+https://github.com/naver/dust3r.git"

echo "=== [7/7] Installing Lang-SAM + jutils ==="
conda run -n "$ENV_NAME" pip install \
    "git+https://github.com/luca-medeiros/lang-segment-anything.git" \
    "git+https://github.com/63days/jutils.git"

echo ""
echo "=== Installation complete! ==="
echo "Activate the environment with:  conda activate $ENV_NAME"
echo ""
echo "Optional (recommended for speed):"
echo "  conda run -n $ENV_NAME pip install flash-attn==2.6.3 --no-build-isolation"
