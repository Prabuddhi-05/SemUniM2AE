#!/usr/bin/env bash
# Standalone local environment. Keeps SAM 2/PyTorch 2 away from UniM2AE venvs.
set -euo pipefail

LABEL_ROOT=${AGHRI_IMAGE_LABEL_ROOT:-/media/prabuddhi/Backup21/UniM2AE_AGHRI_image_labels}
PYTHON=${AGHRI_IMAGE_LABEL_PYTHON:-/usr/bin/python3.10}
SAM_DIR="$LABEL_ROOT/sam2"
VENV=${AGHRI_SAM2_VENV:-/home/prabuddhi/.venv_aghri_sam2_py310}
CHECKPOINT="$LABEL_ROOT/sam2.1_hiera_tiny.pt"
SAM_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4

mkdir -p "$LABEL_ROOT/pip-cache"
export PIP_CACHE_DIR="$LABEL_ROOT/pip-cache"
if [ ! -d "$SAM_DIR/.git" ]; then
  git clone --depth 1 https://github.com/facebookresearch/sam2.git "$SAM_DIR"
fi
CURRENT_COMMIT=$(git -C "$SAM_DIR" rev-parse HEAD)
if [ "$CURRENT_COMMIT" != "$SAM_COMMIT" ]; then
  git -C "$SAM_DIR" fetch --depth 1 origin "$SAM_COMMIT"
  git -C "$SAM_DIR" checkout --detach "$SAM_COMMIT"
fi
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  "$PYTHON" -m venv --clear "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip setuptools wheel
"$VENV/bin/python" -m pip install \
  torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
SAM2_BUILD_CUDA=0 "$VENV/bin/python" -m pip install \
  --no-build-isolation -e "$SAM_DIR"
if [ ! -s "$CHECKPOINT" ]; then
  curl --fail --location --retry 3 \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt \
    --output "$CHECKPOINT.part"
  mv "$CHECKPOINT.part" "$CHECKPOINT"
fi
"$VENV/bin/python" -c 'import torch, sam2; print("torch", torch.__version__, "CUDA", torch.cuda.is_available())'
sha256sum "$CHECKPOINT"
printf 'SAM 2 environment: %s\nSAM 2 checkpoint: %s\n' "$VENV" "$CHECKPOINT"
