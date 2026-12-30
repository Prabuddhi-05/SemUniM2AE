#!/bin/bash
#SBATCH --job-name=unim2ae-setup
#SBATCH --output=logs/setup_%j.out
#SBATCH --time=1-00:00:00
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus=nvidia_rtx_a6000:1
#SBATCH --constraint=nvidia_rtx_a6000

set -euo pipefail
MODE=${1:?Usage: sbatch slurm/setup_env.sh pretrain|finetune}
case "$MODE" in pretrain|finetune) ;; *) echo "Unknown mode: $MODE" >&2; exit 2 ;; esac
PROJECT_ROOT=${SLURM_SUBMIT_DIR:?Submit from the project root}
CONTAINER_IMAGE=${SEMANTIC_CONTAINER_IMAGE:-/work/users/pwariyapperuma/bevfusion_final/docker/bevfusion_final.sqfs}
test -f "$CONTAINER_IMAGE" || { echo "Container image not found: $CONTAINER_IMAGE" >&2; exit 2; }
export MODE PROJECT_ROOT

module load Pyxis Enroot 2>/dev/null || true
srun \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts=/work/users:/work/users \
  --container-workdir="$PROJECT_ROOT" \
  bash -lc '
    set -euo pipefail
    VENV_DIR="$PROJECT_ROOT/.venv_$MODE"
    if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
      python -m venv "$VENV_DIR"
    fi
    source "$VENV_DIR/bin/activate"
    python -m pip install --upgrade pip
    python -m pip install numpy==1.21.6
    python -m pip install "torch==1.9.1+cu111" "torchvision==0.10.1+cu111" \
      -f https://download.pytorch.org/whl/torch_stable.html
    python -m pip install "mmcv-full==1.4.0" \
      -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
    if [[ "$MODE" == pretrain ]]; then
      python -m pip install "mmdet==2.14.0" --no-build-isolation
    else
      python -m pip install "mmdet==2.20.0" --no-build-isolation
    fi
    python -m pip install matplotlib==3.5.2 pyquaternion==0.9.9 \
      scikit-learn==1.1.3 setuptools==59.5.0 scikit-image==0.19.3 \
      timm==0.4.12 "ipython<8.0" ipdb==0.13.13 numba==0.48.0 \
      llvmlite==0.31.0 yapf==0.30.0 huggingface_hub==0.19.4 \
      httpx==0.24.1 trimesh==3.9.29 nuscenes-devkit==1.1.10 \
      future tensorboard
    if [[ "$MODE" == finetune ]]; then
      python -m pip install "torchpack==0.3.1" "mpi4py==3.0.3"
      cd "$PROJECT_ROOT/Finetune/bevfusion"
    else
      cd "$PROJECT_ROOT/Pretrain"
    fi
    python setup.py develop --no-deps
    python -c "import torch, mmcv, mmdet, mmdet3d; print(torch.__version__, mmcv.__version__, mmdet.__version__)"
  '
