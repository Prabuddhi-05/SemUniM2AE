#!/usr/bin/env bash
# One stage of a named semantic experiment. Submit from the repository root.
#SBATCH --job-name=semunim2ae
#SBATCH --output=logs/semantic_%j.out
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --gpus=tesla_v100:4
#SBATCH --constraint=tesla_v100
#SBATCH --qos=long

set -euo pipefail
DATASET=${1:?Usage: sbatch slurm/semantic_stage.sh nuscenes_all|nuscenes_ped|aghri METHOD STAGE}
METHOD=${2:?Specify original|semantic_masking|decoder_semantic|post_mmim_semantic|semantic_masking_decoder_combined}
STAGE=${3:?Specify pretrain|convert|lidar|fusion|eval}
case "$DATASET" in nuscenes_all|nuscenes_ped|aghri) ;; *) echo "Unknown dataset: $DATASET" >&2; exit 2;; esac
case "$METHOD" in original|semantic_masking|decoder_semantic|post_mmim_semantic|semantic_masking_decoder_combined) ;; *) echo "Unknown method: $METHOD" >&2; exit 2;; esac
case "$STAGE" in pretrain|convert|lidar|fusion|eval) ;; *) echo "Unknown stage: $STAGE" >&2; exit 2;; esac

PROJECT_ROOT=${SLURM_SUBMIT_DIR:?Submit from the SemUniM2AE root}
test -f "$PROJECT_ROOT/Pretrain/configs/$DATASET/${DATASET}_${METHOD}.py"
RUN_TAG=${SEMANTIC_RUN_TAG:-v1}
[[ "$RUN_TAG" =~ ^[a-z0-9_]+$ ]] || { echo 'SEMANTIC_RUN_TAG must be lowercase letters, digits, or underscores' >&2; exit 2; }
CONTAINER_IMAGE=${SEMANTIC_CONTAINER_IMAGE:-/work/users/pwariyapperuma/bevfusion_final/docker/bevfusion_final.sqfs}
test -f "$CONTAINER_IMAGE"
if [ "$STAGE" = pretrain ] || [ "$STAGE" = convert ]; then
  VENV_DIR="$PROJECT_ROOT/.venv_pretrain"
else
  VENV_DIR="$PROJECT_ROOT/.venv_finetune"
fi
test -f "$VENV_DIR/bin/activate"
GPU_COUNT=${SLURM_GPUS_ON_NODE:-4}
PORT=$((20000 + SLURM_JOB_ID % 20000))
export PROJECT_ROOT DATASET METHOD STAGE RUN_TAG GPU_COUNT VENV_DIR PORT
export AGHRI_DATA_ROOT=${AGHRI_DATA_ROOT:-/work/users/pwariyapperuma/aghri_nuscenes_full_2026-09-07/derived/AGHRI_nuScenes_camera_lidar_full}
export AGHRI_PKL_ROOT=${AGHRI_PKL_ROOT:-$PROJECT_ROOT/Pretrain/data/aghri_release_pkls}

module load Pyxis Enroot 2>/dev/null || true
srun --container-image="$CONTAINER_IMAGE" \
  --container-mounts=/work/users:/work/users \
  --container-workdir="$PROJECT_ROOT" \
  bash -lc '
    set -euo pipefail
    source "$VENV_DIR/bin/activate"
    export MPLCONFIGDIR="$PROJECT_ROOT/logs/matplotlib_cache"
    export PYTHONPATH="$PROJECT_ROOT/Pretrain:${PYTHONPATH:-}"
    export OMPI_MCA_rmaps_base_oversubscribe=1
    mkdir -p "$MPLCONFIGDIR"
    exec bash "$PROJECT_ROOT/slurm/semantic_run.sh" "$DATASET" "$METHOD" "$STAGE"
  '
