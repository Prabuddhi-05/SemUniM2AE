# Direct Training and Evaluation Commands

This guide provides direct commands for reproducing the SemUniM2AE experiments without using the automated Slurm experiment wrapper (`slurm/semantic_run.sh`).

The commands use the same configurations, training tools and checkpoint selection criteria as the Slurm launchers.

**[Project Overview](../../README.md) | [Experiment Guide](README.md)**

## Environment Setup

All commands must be executed in a compatible CUDA environment with the required pretraining and fine-tuning dependencies, dataset files and GPU resources.

The examples assume that the repository is located at `/work/users/pwariyapperuma/SemUniM2AE`. Update this path according to your local installation.

### Interactive GPU Allocation

When running on the cluster, enter the project container within an interactive GPU allocation before executing the training commands.

The following example requests four NVIDIA V100 GPUs:

```bash
cd /work/users/pwariyapperuma/SemUniM2AE
srun -p gpu --gpus=tesla_v100:4 --constraint=tesla_v100 \
  --cpus-per-task=32 --mem=128G --time=7-00:00:00 --qos=long --pty \
  --container-image=/work/users/pwariyapperuma/bevfusion_final/docker/bevfusion_final.sqfs \
  --container-mounts=/work/users:/work/users \
  --container-workdir="$PWD" bash
```

Adjust the time and memory requirements according to the training stage. For execution on another machine, use an equivalent installed environment.

Use a new run tag for each experiment to prevent outputs and checkpoints from different runs from being mixed.

An automated Slurm batch alternative is provided at the end of this guide.

## nuScenes Mini Experiments

The nuScenes mini experiments support two downstream detection settings:

| Dataset | Detection Target | Training Scans | Validation Scans | Pretraining Epochs |
| --- | --- | ---: | ---: | ---: |
| `nuscenes_all` | All ten detection classes | 323 | 81 | 200 |
| `nuscenes_ped` | Pedestrian only | 323 | 81 | 200 |

Both settings use the complete nuScenes mini dataset and all six synchronised camera views.

Detailed dataset-specific information is available in the following guides:

- [nuScenes Mini – All-Class Experiments](nuscenes_all/README.md)
- [nuScenes Mini – Pedestrian-Only Experiments](nuscenes_ped/README.md)

### Experiment Configuration

The following parameters can be modified to select the experimental setting:

| Parameter | Description |
| --- | --- |
| `DATASET` | `nuscenes_all` or `nuscenes_ped` |
| `METHOD` | `original`, `semantic_masking`, `decoder_semantic`, `post_mmim_semantic` or `semantic_masking_decoder_combined` |
| `TAG` | User-defined experiment identifier. |
| `GPUS` | Number of GPUs used for training. |

Ensure that the nuScenes mini PKLs, LiDAR point clouds, camera images and LiDARSeg labels are available at the configured data paths.

Set the experiment parameters and initialise the corresponding configuration and output paths:

```bash
cd /work/users/pwariyapperuma/SemUniM2AE
export PROJECT_ROOT="$PWD"
export PYTHONPATH="$PROJECT_ROOT/Pretrain:$PYTHONPATH"
export OMPI_MCA_rmaps_base_oversubscribe=1
export PORT=29503
DATASET=nuscenes_all
METHOD=semantic_masking
TAG=manual1
GPUS=4
NAME=$(printf 'semantic_%s_%s_%s_e200' "$DATASET" "$METHOD" "$TAG")
PRETRAIN_RUN="$PROJECT_ROOT/Pretrain/work_dirs/$NAME"
CONVERTED="$PROJECT_ROOT/Finetune/bevfusion/pretrained/$NAME"
LIDAR_RUN="$PROJECT_ROOT/Finetune/bevfusion/runs/$NAME"_lidar
FUSION_RUN="$PROJECT_ROOT/Finetune/bevfusion/runs/$NAME"_fusion
PRETRAIN_CFG=$(printf 'configs/%s/%s_%s.py' "$DATASET" "$DATASET" "$METHOD")

case "$DATASET" in
  nuscenes_all)
    LIDAR_CFG=configs/nuscenes/det/transfusion/secfpn/lidar/sstv2.yaml
    FUSION_CFG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/unim2ae_MMIM.yaml
    SELECTOR=tools/select_nuscenes_allclass_checkpoint.py
    ;;
  nuscenes_ped)
    LIDAR_CFG=configs/nuscenes/det/transfusion/secfpn/lidar/sstv2_mini_pedestrian_all.yaml
    FUSION_CFG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/unim2ae_MMIM_mini_pedestrian_all.yaml
    SELECTOR=tools/select_mini_pedestrian_checkpoint.py
    ;;
  *)
    echo "Select nuscenes_all or nuscenes_ped here" >&2
    exit 2
    ;;
esac
```

### Stage 1: Masked Autoencoder Pretraining

Activate the pretraining environment and train the multimodal masked autoencoder for 200 epochs using the selected semantic pretraining configuration.

```bash
source "$PROJECT_ROOT/.venv_pretrain/bin/activate"
cd "$PROJECT_ROOT/Pretrain"
bash tools/dist_train.sh "$PRETRAIN_CFG" "$GPUS" \
  --work-dir "$PRETRAIN_RUN" --no-validate
```

### Stage 2: Checkpoint Conversion

Convert the final pretraining checkpoint into the formats required by the downstream BEVFusion detectors.

The conversion generates two checkpoint files:

| Checkpoint | Description |
| --- | --- |
| `unim2ae-pre.pth` | Converted multimodal pretrained weights. |
| `unim2ae-lidar-only-pre.pth` | Converted pretrained weights for LiDAR-only detector initialisation. |

```bash
mkdir -p "$CONVERTED"
python tools/convert.py --source "$PRETRAIN_RUN/epoch_200.pth" \
  --target "$CONVERTED/unim2ae-pre.pth" \
  > "$CONVERTED/conversion_keys.log"
test -s "$CONVERTED/unim2ae-pre.pth"
test -s "$CONVERTED/unim2ae-lidar-only-pre.pth"
deactivate
```

### Stage 3: LiDAR-Only Detector Training

Activate the fine-tuning environment and initialise the LiDAR-only detector using the converted pretrained LiDAR weights.

```bash
source "$PROJECT_ROOT/.venv_finetune/bin/activate"
cd "$PROJECT_ROOT/Finetune/bevfusion"
torchpack dist-run -v -np "$GPUS" python tools/train.py "$LIDAR_CFG" \
  --run-dir "$LIDAR_RUN" \
  --load_from "$CONVERTED/unim2ae-lidar-only-pre.pth" \
  --checkpoint_config.max_keep_ckpts 20
```

### Stage 4: Camera–LiDAR Fusion Detector Training

Select the best LiDAR-only detector checkpoint using the corresponding validation metric:

- **nuScenes mini (all classes):** Standard ten-class validation mAP.
- **nuScenes mini (pedestrian):** Mean pedestrian AP across the four nuScenes distance thresholds.

Merge the selected LiDAR detector checkpoint with the pretrained camera and MMIM weights to initialise the fusion detector.

```bash
LIDAR_CKPT=$(python "$SELECTOR" "$LIDAR_RUN" --path-only)
python tools/convert.py --source "$LIDAR_CKPT" \
  --fuser "$CONVERTED/unim2ae-pre.pth" \
  --target "$CONVERTED/unim2ae-stage1.pth" --stage2 \
  > "$CONVERTED/stage2_conversion_keys.log"
test -s "$CONVERTED/unim2ae-stage1.pth"
```

Train the camera–LiDAR fusion detector using the resulting initialisation checkpoint:

```bash
torchpack dist-run -v -np "$GPUS" python tools/train.py "$FUSION_CFG" \
  --run-dir "$FUSION_RUN" \
  --load_from "$CONVERTED/unim2ae-stage1.pth" \
  --evaluation.interval 1 --checkpoint_config.max_keep_ckpts 10
```

### Stage 5: Evaluation

Select the best fusion checkpoint using the same dataset-specific validation metric and evaluate it on the complete 81-scan nuScenes mini validation split.

Use one available GPU for the evaluation command.

```bash
FUSION_CKPT=$(python "$SELECTOR" "$FUSION_RUN" --path-only)
torchpack dist-run -np 1 python tools/test.py \
  "$FUSION_CFG" "$FUSION_CKPT" --eval bbox
```

### Single-GPU Execution

For single-GPU pretraining, use `python tools/train.py` with the same configuration, working directory and `--no-validate` options.

For downstream detector training, set `GPUS=1`.

Check the available GPU memory before executing single-GPU training.

## AGHRI Experiments

The AGHRI experimental setting uses three raw fisheye camera views, one LiDAR keyframe per sample and a single `human` detection class.

The multimodal masked autoencoder is pretrained for 50 epochs using dataset-specific configurations.

Further information on dataset preparation, point-level semantic pseudo-labels and experimental results is available in the [AGHRI Experiment Guide](aghri/README.md).

### Experiment Configuration

Set the converted AGHRI dataset and PKL roots according to their actual locations.

The semantic pretraining methods also require the SAM 2 training pseudo-labels, which must be available in `Pretrain/data/aghri_sam2_labels_v1/`.

Initialise the experiment parameters and output paths:

```bash
cd /work/users/pwariyapperuma/SemUniM2AE
export PROJECT_ROOT="$PWD"
export PYTHONPATH="$PROJECT_ROOT/Pretrain:$PYTHONPATH"
export OMPI_MCA_rmaps_base_oversubscribe=1
export PORT=29503
export AGHRI_DATA_ROOT=/work/users/pwariyapperuma/aghri_nuscenes_full_2026-09-07/derived/AGHRI_nuScenes_camera_lidar_full
export AGHRI_PKL_ROOT="$PROJECT_ROOT/Pretrain/data/aghri_release_pkls"
METHOD=semantic_masking
TAG=manual1
GPUS=4
NAME=$(printf 'semantic_aghri_%s_%s_e50' "$METHOD" "$TAG")
PRETRAIN_RUN="$PROJECT_ROOT/Pretrain/work_dirs/$NAME"
CONVERTED="$PROJECT_ROOT/Finetune/bevfusion/pretrained/$NAME"
LIDAR_RUN="$PROJECT_ROOT/Finetune/bevfusion/runs/$NAME"_lidar
FUSION_RUN="$PROJECT_ROOT/Finetune/bevfusion/runs/$NAME"_fusion
PRE="$CONVERTED/epoch_50"
```

### Stage 1: Masked Autoencoder Pretraining

Activate the pretraining environment and train the multimodal masked autoencoder for 50 epochs using the selected AGHRI pretraining configuration.

```bash
source "$PROJECT_ROOT/.venv_pretrain/bin/activate"
cd "$PROJECT_ROOT/Pretrain"
bash tools/dist_train.sh "configs/aghri/aghri_$METHOD.py" "$GPUS" \
  --work-dir "$PRETRAIN_RUN" --no-validate --cfg-options \
  "data.train.data_root=$AGHRI_DATA_ROOT" \
  "data.val.data_root=$AGHRI_DATA_ROOT" \
  "data.train.ann_file=$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_train.pkl" \
  "data.val.ann_file=$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl"
```

### Stage 2: Checkpoint Conversion

Convert the epoch-50 pretraining checkpoint into the multimodal and LiDAR-only formats required for downstream AGHRI detector training.

```bash
python tools/convert_aghri_epochs.py --source-dir "$PRETRAIN_RUN" \
  --target-dir "$CONVERTED" --epochs 50
test -s "$PRE/unim2ae-pre.pth"
test -s "$PRE/unim2ae-lidar-only-pre.pth"
deactivate
```

### Stage 3: LiDAR-Only Detector Training

Activate the fine-tuning environment and train the AGHRI LiDAR-only detector using the converted pretrained LiDAR weights.

The AGHRI checkpoint loader supports the converted AGHRI checkpoints and retains the single-class detection head for subsequent fusion training.

```bash
source "$PROJECT_ROOT/.venv_finetune/bin/activate"
cd "$PROJECT_ROOT/Finetune/bevfusion"
torchpack dist-run -np "$GPUS" python tools/train_aghri.py \
  configs/aghri/lidar/sstv2.yaml --run-dir "$LIDAR_RUN" \
  --aghri-pretrained-checkpoint "$PRE/unim2ae-lidar-only-pre.pth" \
  --dataset_root "$AGHRI_DATA_ROOT" \
  --train_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_train.pkl" \
  --val_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl" \
  --test_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl"
```

### Stage 4: Camera–LiDAR Fusion Detector Training

Select the best LiDAR detector checkpoint based on AGHRI validation mAP.

Combine the selected LiDAR detector checkpoint with the multimodal pretrained weights to initialise the AGHRI fusion detector.

```bash
python tools/select_aghri_point_best.py --run-dir "$LIDAR_RUN" \
  --output "$LIDAR_RUN/best_selection.json"
LIDAR_CKPT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' \
  "$LIDAR_RUN/best_selection.json")
python tools/prepare_aghri_fusion_init.py \
  --lidar-detector "$LIDAR_CKPT" \
  --pretrained "$PRE/unim2ae-pre.pth" \
  --output "$PRE/unim2ae-fusion-init.pth"
```

Train the distortion-aware fisheye camera–LiDAR fusion detector using the prepared initialisation checkpoint:

```bash
torchpack dist-run -np "$GPUS" python tools/train_aghri.py \
  configs/aghri/fusion/unim2ae_mmim_fisheye.yaml \
  --run-dir "$FUSION_RUN" \
  --aghri-pretrained-checkpoint "$PRE/unim2ae-fusion-init.pth" \
  --aghri-include-class-head --aghri-require-fusion-weights \
  --dataset_root "$AGHRI_DATA_ROOT" \
  --train_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_train.pkl" \
  --val_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl" \
  --test_ann_file "$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl"
```

### Stage 5: Evaluation

Select the best fusion detector checkpoint based on AGHRI validation mAP and evaluate it on the complete validation split.

```bash
python tools/select_aghri_point_best.py --run-dir "$FUSION_RUN" \
  --output "$FUSION_RUN/best_selection.json"
FUSION_CKPT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' \
  "$FUSION_RUN/best_selection.json")
EVAL_DIR="$FUSION_RUN/eval/val_$(basename "$FUSION_CKPT" .pth)"
mkdir -p "$EVAL_DIR"
torchpack dist-run -np 1 python tools/test.py \
  "$FUSION_RUN/configs.yaml" "$FUSION_CKPT" --eval bbox \
  --out "$EVAL_DIR/predictions.pkl" \
  --eval-options "jsonfile_prefix=$EVAL_DIR/metrics" \
  --cfg-options "data.test.dataset_root=$AGHRI_DATA_ROOT" \
  "data.test.ann_file=$AGHRI_PKL_ROOT/aghri_fisheye_lidar_infos_val.pkl"
```

**Evaluation Note:** This command evaluates the AGHRI validation split only. It does not evaluate the held-out test split.

## Slurm Execution

As an alternative to direct execution, the automated Slurm launchers can be used to submit the complete five-stage training pipeline:

1. Masked autoencoder pretraining.
2. Checkpoint conversion.
3. LiDAR-only detector training.
4. Camera–LiDAR fusion detector training.
5. Full validation.

Each stage is submitted with an `afterok` dependency on the successful completion of the preceding stage.

The launchers use the same training tools and arguments as the direct commands described above, within the configured project container.

### Running Complete Experiments

From the repository root on the cluster login node, submit an experiment using the corresponding dataset, method and run tag.

```bash
cd /work/users/pwariyapperuma/SemUniM2AE
bash slurm/submit_semantic_chain.sh nuscenes_all semantic_masking batch1
bash slurm/submit_semantic_chain.sh nuscenes_ped semantic_masking batch1
bash slurm/submit_semantic_chain.sh aghri semantic_masking batch1
```

Use a new run tag for each experiment. The output job manifest is saved under `logs/`.

### Running Individual Stages

Individual stages can be submitted after their required prerequisite stages have been completed.

For example, to submit the LiDAR-only detector training stage:

```bash
sbatch --export=ALL,SEMANTIC_RUN_TAG=batch1 \
  slurm/semantic_stage.sh nuscenes_all semantic_masking lidar
```

### Slurm Launchers

| Script | Description |
| --- | --- |
| [`submit_semantic_chain.sh`](../../slurm/submit_semantic_chain.sh) | Submits the complete five-stage experiment with job dependencies. |
| [`semantic_stage.sh`](../../slurm/semantic_stage.sh) | Submits an individual experiment stage. |
| [`semantic_run.sh`](../../slurm/semantic_run.sh) | Executes the corresponding experiment-stage commands. |

The direct commands described in this guide invoke the underlying training and evaluation tools, rather than an additional experiment wrapper.

## Semantic Masking Visualisation

The following commands generate semantic masking and reconstruction figures for the three experimental settings.

Run these commands from the `Pretrain/` directory with the pretraining environment active and an available GPU.

Replace the checkpoint paths with those of an existing semantic-masking-only pretraining experiment.

```bash
cd "$PROJECT_ROOT/Pretrain"
python tools/visualize_semantic_masking.py \
  --config configs/nuscenes_all/nuscenes_all_semantic_masking.py \
  --checkpoint work_dirs/semantic_nuscenes_all_semantic_masking_v1_e200/epoch_200.pth \
  --output-dir viz/nuscenes_all/semantic_masking/v1/validation/figures --num-samples 6
python tools/visualize_mini_pedestrian_masking.py \
  --config configs/nuscenes_ped/nuscenes_ped_semantic_masking.py \
  --checkpoint work_dirs/semantic_nuscenes_ped_semantic_masking_v1_e200/epoch_200.pth \
  --output-dir viz/nuscenes_ped/semantic_masking/v1/validation/figures --num-samples 6
python tools/visualize_aghri_semantic_masking.py \
  --config configs/aghri/aghri_semantic_masking.py \
  --checkpoint work_dirs/semantic_aghri_semantic_masking_v1_e50/epoch_50.pth \
  --ann-file "$AGHRI_TEST_PKL" --data-root "$AGHRI_DATA_ROOT" \
  --label-dir "$AGHRI_VIZ_LABEL_DIR" \
  --output-dir viz/aghri/semantic_masking/v1/test/figures --num-samples 6
```

