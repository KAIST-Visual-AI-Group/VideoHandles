#!/usr/bin/env bash
# Environment for VideoHandles with Wan 2.2
set -euo pipefail
cd "$(dirname "$0")"
ENV=${ENV:-videohandles_wan}

conda create -y -n "$ENV" python=3.10
RUN="conda run --no-capture-output -n $ENV"
$RUN pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
$RUN pip install -r requirements.txt

fetch() {  # name, url, commit
    [ -d "third_party/$1" ] || git clone "$2" "third_party/$1"
    git -C "third_party/$1" checkout -q "$3"
    git -C "third_party/$1" submodule update --init --recursive
}
mkdir -p third_party
fetch Depth-Anything-3 https://github.com/ByteDance-Seed/Depth-Anything-3 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
fetch vggt-omega https://github.com/facebookresearch/vggt-omega 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
echo "Done. Run: conda activate $ENV"
