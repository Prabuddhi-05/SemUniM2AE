#!/usr/bin/env bash
# Commands executed inside the project environments, also usable without Slurm.
set -euo pipefail
DATASET=${1:?Specify nuscenes_all|nuscenes_ped|aghri}
METHOD=${2:?Specify a method}
STAGE=${3:?Specify pretrain|convert|lidar|fusion|eval}
case "$DATASET" in nuscenes_all|nuscenes_ped|aghri) ;; *) exit 2;; esac
case "$METHOD" in original|semantic_masking|decoder_semantic|post_mmim_semantic|semantic_masking_decoder_combined) ;; *) exit 2;; esac
case "$STAGE" in pretrain|convert|lidar|fusion|eval) ;; *) exit 2;; esac
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
RUN_TAG=${RUN_TAG:-${SEMANTIC_RUN_TAG:-v1}}
[[ "$RUN_TAG" =~ ^[a-z0-9_]+$ ]] || { echo 'Invalid run tag' >&2; exit 2; }
GPU_COUNT=${GPU_COUNT:-1}
if [ "$DATASET" = aghri ]; then EPOCHS=50; else EPOCHS=200; fi
NAME="semantic_${DATASET}_${METHOD}_${RUN_TAG}_e${EPOCHS}"
PRETRAIN_RUN="$PROJECT_ROOT/Pretrain/work_dirs/$NAME"
PRETRAINED="$PROJECT_ROOT/Finetune/bevfusion/pretrained/$NAME"
LIDAR_RUN="$PROJECT_ROOT/Finetune/bevfusion/runs/${NAME}_lidar"
FUSION_RUN="$PROJECT_ROOT/Finetune/bevfusion/runs/${NAME}_fusion"
CONFIG="configs/$DATASET/${DATASET}_${METHOD}.py"
test -f "$PROJECT_ROOT/Pretrain/$CONFIG"
mkdir -p "$PROJECT_ROOT/logs/matplotlib_cache"
export MPLCONFIGDIR="$PROJECT_ROOT/logs/matplotlib_cache"
export OMPI_MCA_rmaps_base_oversubscribe=1

if [ "$DATASET" = aghri ]; then
  AGHRI_DATA_ROOT=${AGHRI_DATA_ROOT:-/work/users/pwariyapperuma/aghri_nuscenes_full_2026-09-07/derived/AGHRI_nuScenes_camera_lidar_full}
  AGHRI_PKL_ROOT=${AGHRI_PKL_ROOT:-$PROJECT_ROOT/Pretrain/data/aghri_release_pkls}
  test -d "$AGHRI_DATA_ROOT/samples/lidar"
  for split in train val; do test -s "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_${split}.pkl"; done
  if [ "$METHOD" != original ] && [ "$STAGE" = pretrain ]; then
    LABEL_DIR="$PROJECT_ROOT/Pretrain/data/aghri_sam2_labels_v1"
    test -s "$LABEL_DIR/run_config.json"
    test -n "$(find "$LABEL_DIR" -maxdepth 1 -name '*.npz' -print -quit)"
  fi
else
  for split in train val; do
    test -s "$PROJECT_ROOT/Pretrain/data/nuscenes/nuscenes_infos_${split}.pkl"
    test -s "$PROJECT_ROOT/Finetune/bevfusion/data/nuscenes/nuscenes_infos_${split}.pkl"
  done
  if [ "$METHOD" != original ] && [ "$STAGE" = pretrain ]; then
    test -d "$PROJECT_ROOT/Pretrain/data/nuscenes/lidarseg/v1.0-mini"
  fi
fi

if [ "$STAGE" = pretrain ]; then
  test ! -e "$PRETRAIN_RUN" || { echo "Existing output: $PRETRAIN_RUN" >&2; exit 2; }
  cd "$PROJECT_ROOT/Pretrain"
  EXTRA=()
  if [ "$DATASET" = aghri ]; then
    EXTRA=(--cfg-options \
      "data.train.data_root=$AGHRI_DATA_ROOT" \
      "data.val.data_root=$AGHRI_DATA_ROOT" \
      "data.train.ann_file=$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_train.pkl" \
      "data.val.ann_file=$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl")
  fi
  echo "Pretraining $DATASET / $METHOD on $GPU_COUNT GPU(s) -> $PRETRAIN_RUN"
  bash tools/dist_train.sh "$CONFIG" "$GPU_COUNT" \
    --work-dir "$PRETRAIN_RUN" --no-validate "${EXTRA[@]}"
  exit 0
fi

if [ "$STAGE" = convert ]; then
  cd "$PROJECT_ROOT/Pretrain"
  test -s "$PRETRAIN_RUN/epoch_${EPOCHS}.pth"
  test ! -e "$PRETRAINED" || { echo "Existing output: $PRETRAINED" >&2; exit 2; }
  mkdir -p "$PRETRAINED"
  if [ "$DATASET" = aghri ]; then
    python tools/convert_aghri_epochs.py --source-dir "$PRETRAIN_RUN" \
      --target-dir "$PRETRAINED" --epochs "$EPOCHS"
  else
    python tools/convert.py --source "$PRETRAIN_RUN/epoch_${EPOCHS}.pth" \
      --target "$PRETRAINED/unim2ae-pre.pth" \
      > "$PRETRAINED/conversion_keys.log"
  fi
  echo "Converted $PRETRAIN_RUN/epoch_${EPOCHS}.pth -> $PRETRAINED"
  exit 0
fi

cd "$PROJECT_ROOT/Finetune/bevfusion"
if [ "$DATASET" = aghri ]; then
  LIDAR_CONFIG=configs/aghri/lidar/sstv2.yaml
  FUSION_CONFIG=configs/aghri/fusion/unim2ae_mmim_fisheye.yaml
  PRETRAINED="$PRETRAINED/epoch_${EPOCHS}"
elif [ "$DATASET" = nuscenes_ped ]; then
  LIDAR_CONFIG=configs/nuscenes/det/transfusion/secfpn/lidar/sstv2_mini_pedestrian_all.yaml
  FUSION_CONFIG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/unim2ae_MMIM_mini_pedestrian_all.yaml
else
  LIDAR_CONFIG=configs/nuscenes/det/transfusion/secfpn/lidar/sstv2.yaml
  FUSION_CONFIG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/unim2ae_MMIM.yaml
fi
test -f "$LIDAR_CONFIG" && test -f "$FUSION_CONFIG"

select_checkpoint() {
  local run_dir=$1
  case "$DATASET" in
    nuscenes_all) python tools/select_nuscenes_allclass_checkpoint.py "$run_dir" --path-only ;;
    nuscenes_ped) python tools/select_mini_pedestrian_checkpoint.py "$run_dir" --path-only ;;
    aghri)
      python tools/select_aghri_point_best.py --run-dir "$run_dir" \
        --output "$run_dir/best_selection.json" >/dev/null
      python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' \
        "$run_dir/best_selection.json" ;;
  esac
}

if [ "$STAGE" = lidar ]; then
  test -s "$PRETRAINED/unim2ae-lidar-only-pre.pth"
  test ! -e "$LIDAR_RUN" || { echo "Existing output: $LIDAR_RUN" >&2; exit 2; }
  if [ "$DATASET" = aghri ]; then
    torchpack dist-run -np "$GPU_COUNT" python tools/train_aghri.py \
      "$LIDAR_CONFIG" --run-dir "$LIDAR_RUN" \
      --aghri-pretrained-checkpoint "$PRETRAINED/unim2ae-lidar-only-pre.pth" \
      --dataset_root "$AGHRI_DATA_ROOT" \
      --train_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_train.pkl" \
      --val_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl" \
      --test_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl"
  else
    torchpack dist-run -v -np "$GPU_COUNT" python tools/train.py \
      "$LIDAR_CONFIG" --run-dir "$LIDAR_RUN" \
      --load_from "$PRETRAINED/unim2ae-lidar-only-pre.pth" \
      --checkpoint_config.max_keep_ckpts 20
  fi
elif [ "$STAGE" = fusion ]; then
  test -s "$PRETRAINED/unim2ae-pre.pth"
  test ! -e "$FUSION_RUN" || { echo "Existing output: $FUSION_RUN" >&2; exit 2; }
  LIDAR_CKPT=$(select_checkpoint "$LIDAR_RUN")
  test -s "$LIDAR_CKPT"
  echo "Selected LiDAR checkpoint: $LIDAR_CKPT"
  if [ "$DATASET" = aghri ]; then
    FUSION_INIT="$PRETRAINED/unim2ae-fusion-init.pth"
    python tools/prepare_aghri_fusion_init.py \
      --lidar-detector "$LIDAR_CKPT" \
      --pretrained "$PRETRAINED/unim2ae-pre.pth" --output "$FUSION_INIT"
    torchpack dist-run -np "$GPU_COUNT" python tools/train_aghri.py \
      "$FUSION_CONFIG" --run-dir "$FUSION_RUN" \
      --aghri-pretrained-checkpoint "$FUSION_INIT" \
      --aghri-include-class-head --aghri-require-fusion-weights \
      --dataset_root "$AGHRI_DATA_ROOT" \
      --train_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_train.pkl" \
      --val_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl" \
      --test_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl"
  else
    python tools/convert.py --source "$LIDAR_CKPT" \
      --fuser "$PRETRAINED/unim2ae-pre.pth" \
      --target "$PRETRAINED/unim2ae-stage1.pth" --stage2 \
      > "$PRETRAINED/stage2_conversion_keys.log"
    test -s "$PRETRAINED/unim2ae-stage1.pth"
    torchpack dist-run -v -np "$GPU_COUNT" python tools/train.py \
      "$FUSION_CONFIG" --run-dir "$FUSION_RUN" \
      --load_from "$PRETRAINED/unim2ae-stage1.pth" \
      --evaluation.interval 1 --checkpoint_config.max_keep_ckpts 10
  fi
else
  FUSION_CKPT=$(select_checkpoint "$FUSION_RUN")
  test -s "$FUSION_CKPT"
  echo "Evaluating full validation split with $FUSION_CKPT"
  if [ "$DATASET" = aghri ]; then
    EVAL_DIR="$FUSION_RUN/eval/val_$(basename "${FUSION_CKPT%.pth}")"
    mkdir -p "$EVAL_DIR"
    torchpack dist-run -np "$GPU_COUNT" python tools/test.py \
      "$FUSION_RUN/configs.yaml" "$FUSION_CKPT" --eval bbox \
      --out "$EVAL_DIR/predictions.pkl" \
      --eval-options "jsonfile_prefix=$EVAL_DIR/metrics" \
      --cfg-options "data.test.dataset_root=$AGHRI_DATA_ROOT" \
      "data.test.ann_file=$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl"
  else
    torchpack dist-run -np "$GPU_COUNT" python tools/test.py \
      "$FUSION_CONFIG" "$FUSION_CKPT" --eval bbox
  fi
fi
