#!/usr/bin/env bash
# Four-panel validation/test figures from a semantic-masking checkpoint.
#SBATCH --job-name=sem-mask-viz
#SBATCH --output=logs/semantic_viz_%j.out
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --gpus=tesla_v100:1
#SBATCH --constraint=tesla_v100

set -euo pipefail
DATASET=${1:?Usage: sbatch slurm/semantic_visualize.sh nuscenes_all|nuscenes_ped|aghri [run_tag] [num_samples]}
case "$DATASET" in nuscenes_all|nuscenes_ped|aghri) ;; *) exit 2;; esac
RUN_TAG=${2:-v1}
NUM_SAMPLES=${3:-6}
[[ "$RUN_TAG" =~ ^[a-z0-9_]+$ ]] || exit 2
[[ "$NUM_SAMPLES" =~ ^[0-9]+$ ]] || exit 2
PROJECT_ROOT=${SLURM_SUBMIT_DIR:?Submit from the repository root}
if [ "$DATASET" = aghri ]; then EPOCHS=50; else EPOCHS=200; fi
CONFIG="configs/$DATASET/${DATASET}_semantic_masking.py"
CHECKPOINT=${SEMANTIC_VIZ_CHECKPOINT:-$PROJECT_ROOT/Pretrain/work_dirs/semantic_${DATASET}_semantic_masking_${RUN_TAG}_e${EPOCHS}/epoch_${EPOCHS}.pth}
if [ "$DATASET" = aghri ]; then VIZ_SPLIT=test; else VIZ_SPLIT=validation; fi
OUTPUT_DIR="$PROJECT_ROOT/Pretrain/viz/$DATASET/semantic_masking/$RUN_TAG/$VIZ_SPLIT/figures"
VENV_DIR="$PROJECT_ROOT/.venv_pretrain"
CONTAINER_IMAGE=${SEMANTIC_CONTAINER_IMAGE:-/work/users/pwariyapperuma/bevfusion_final/docker/bevfusion_final.sqfs}
test -s "$CHECKPOINT" && test -f "$VENV_DIR/bin/activate"
export PROJECT_ROOT DATASET CONFIG CHECKPOINT OUTPUT_DIR NUM_SAMPLES VENV_DIR
export AGHRI_DATA_ROOT=${AGHRI_DATA_ROOT:-/work/users/pwariyapperuma/aghri_nuscenes_full_2026-09-07/derived/AGHRI_nuScenes_camera_lidar_full}
export AGHRI_TEST_PKL=${AGHRI_TEST_PKL:-/work/users/pwariyapperuma/aghri_nuscenes_pkl_variants_2026-09-12/derived/fisheye_lidar/aghri_fisheye_lidar_infos_test.pkl}
export AGHRI_VIZ_LABEL_DIR=${AGHRI_VIZ_LABEL_DIR:-$PROJECT_ROOT/Pretrain/data/aghri_sam2_test_viz_labels}
module load Pyxis Enroot 2>/dev/null || true
srun --container-image="$CONTAINER_IMAGE" \
  --container-mounts=/work/users:/work/users \
  --container-workdir="$PROJECT_ROOT" \
  bash -lc '
    set -euo pipefail
    source "$VENV_DIR/bin/activate"
    export PYTHONPATH="$PROJECT_ROOT/Pretrain:${PYTHONPATH:-}"
    export MPLCONFIGDIR="$PROJECT_ROOT/logs/matplotlib_cache"
    mkdir -p "$MPLCONFIGDIR" "$OUTPUT_DIR"
    cd "$PROJECT_ROOT/Pretrain"
    case "$DATASET" in
      nuscenes_all)
        python -u tools/visualize_semantic_masking.py \
          --config "$CONFIG" --checkpoint "$CHECKPOINT" \
          --output-dir "$OUTPUT_DIR" --num-samples "$NUM_SAMPLES" ;;
      nuscenes_ped)
        python -u tools/visualize_mini_pedestrian_masking.py \
          --config "$CONFIG" --checkpoint "$CHECKPOINT" \
          --output-dir "$OUTPUT_DIR" --num-samples "$NUM_SAMPLES" ;;
      aghri)
        test -s "$AGHRI_TEST_PKL"
        test -s "$AGHRI_VIZ_LABEL_DIR/run_config.json"
        python -u tools/visualize_aghri_semantic_masking.py \
          --config "$CONFIG" --checkpoint "$CHECKPOINT" \
          --ann-file "$AGHRI_TEST_PKL" --data-root "$AGHRI_DATA_ROOT" \
          --label-dir "$AGHRI_VIZ_LABEL_DIR" \
          --output-dir "$OUTPUT_DIR" --num-samples "$NUM_SAMPLES" ;;
    esac
  '
