#!/usr/bin/env bash
# Submit pretrain -> convert -> LiDAR -> fusion -> full validation.
set -euo pipefail
DATASET=${1:?Usage: bash slurm/submit_semantic_chain.sh nuscenes_all|nuscenes_ped|aghri METHOD [run_tag]}
METHOD=${2:?Specify original|semantic_masking|decoder_semantic|post_mmim_semantic|semantic_masking_decoder_combined}
RUN_TAG=${3:-v1}
case "$DATASET" in nuscenes_all|nuscenes_ped|aghri) ;; *) echo "Unknown dataset: $DATASET" >&2; exit 2;; esac
case "$METHOD" in original|semantic_masking|decoder_semantic|post_mmim_semantic|semantic_masking_decoder_combined) ;; *) echo "Unknown method: $METHOD" >&2; exit 2;; esac
[[ "$RUN_TAG" =~ ^[a-z0-9_]+$ ]] || { echo 'run_tag must be lowercase letters, digits, or underscores' >&2; exit 2; }
command -v sbatch >/dev/null || { echo 'Run this on a Slurm login node' >&2; exit 2; }
test -f "Pretrain/configs/$DATASET/${DATASET}_${METHOD}.py" || { echo 'Submit from the repository root' >&2; exit 2; }
if [ "$DATASET" = aghri ]; then EPOCHS=50; else EPOCHS=200; fi
NAME="semantic_${DATASET}_${METHOD}_${RUN_TAG}_e${EPOCHS}"
MANIFEST="logs/${NAME}_jobs.tsv"
for path in "Pretrain/work_dirs/$NAME" \
  "Finetune/bevfusion/pretrained/$NAME" \
  "Finetune/bevfusion/runs/${NAME}_lidar" \
  "Finetune/bevfusion/runs/${NAME}_fusion" "$MANIFEST"; do
  test ! -e "$path" || { echo "Existing output: $path; choose another run_tag" >&2; exit 2; }
done
mkdir -p logs
printf 'stage\tjob_id\tdepends_on\n' > "$MANIFEST"
EXCLUDE=${SEMANTIC_EXCLUDE_NODES:-hpc-novel-gpu04}
EXCLUDE_ARGS=()
if [ -n "$EXCLUDE" ]; then EXCLUDE_ARGS=(--exclude="$EXCLUDE"); fi
PREVIOUS=-
for STAGE in pretrain convert lidar fusion eval; do
  DEPENDENCY_ARGS=()
  GPU_ARGS=()
  if [ "$PREVIOUS" != - ]; then DEPENDENCY_ARGS=(--dependency="afterok:$PREVIOUS"); fi
  if [ "$STAGE" = convert ] || [ "$STAGE" = eval ]; then
    GPU_ARGS=(--gpus=tesla_v100:1 --cpus-per-task=8 --mem=32G --time=12:00:00)
  fi
  RESPONSE=$(sbatch --parsable "${EXCLUDE_ARGS[@]}" "${DEPENDENCY_ARGS[@]}" \
    "${GPU_ARGS[@]}" --export="ALL,SEMANTIC_RUN_TAG=$RUN_TAG" \
    slurm/semantic_stage.sh "$DATASET" "$METHOD" "$STAGE")
  JOB_ID=${RESPONSE%%;*}
  [[ "$JOB_ID" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $RESPONSE" >&2; exit 2; }
  printf '%s\t%s\t%s\n' "$STAGE" "$JOB_ID" "$PREVIOUS" | tee -a "$MANIFEST"
  PREVIOUS=$JOB_ID
done
echo "Manifest: $MANIFEST"
