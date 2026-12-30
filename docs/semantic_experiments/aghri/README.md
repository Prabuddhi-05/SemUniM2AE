# AGHRI – Human Detection Experiments

This experimental setting evaluates semantic guidance during multimodal masked autoencoder pretraining for downstream 3D human detection using fisheye cameras and LiDAR in agricultural and off-road environments.

**[Project Overview](../../../README.md) | [Experiment Guide](../README.md) | [Direct Commands Guide](../DIRECT_COMMANDS.md)**

## Dataset and Detection Task

The experiments use the [AGHRI dataset](https://doi.org/10.24385/lincoln.32982638), which captures humans in close proximity to agricultural and off-road robots.

| Dataset Property | Description |
| --- | --- |
| Camera Input | Three raw fisheye images: front, left and right |
| LiDAR Input | One five-column LiDAR keyframe per sample |
| Detection Classes | Human only |
| Camera Distortion Model | Equidistant |
| Pretraining Grid | ±24 m in XY |
| Pretraining Grid Spacing | 0.24 m |
| Point-Level Semantic Labels | Weak binary pseudo-labels |

The equidistant camera distortion model is used during pretraining. The downstream fusion detector uses [`AGHRIDepthLSSTransform`](../../../Finetune/bevfusion/mmdet3d/models/vtransforms/aghri_depth_lss.py) for fisheye-aware depth-guided LSS.

Further information on the dataset and downstream detection framework is available in the [AGHRI Dataset Paper](https://doi.org/10.1016/j.compag.2026.112705) and the [AGHRI-BEVFusion Repository](https://github.com/Prabuddhi-05/AGHRI-BEVFusion).

### Dataset Preparation

The [AGHRI-nuScenes-tools](https://github.com/Prabuddhi-05/AGHRI-nuScenes-tools) repository provides the dataset conversion and PKL generation tools required to prepare the nuScenes-style AGHRI representation.

The experiments use the converted dataset and the PKL files provided under:

```text
fisheye_lidar/pkls/
```

The converter's scene split contains 52 training scenes. However, the specific training PKL used for the released pseudo-labels and multimodal masked autoencoder pretraining contains **10,706 scans from 51 scenes**.

Ensure that the converted dataset, PKL files and released pseudo-labels correspond to the same dataset representation when reproducing the reported experiments.

The original sensor files and PKL files are not distributed with this repository.

## AGHRI Point Pseudo-Labels

AGHRI does not contain manually annotated point-level semantic labels. The semantic pretraining methods therefore use weak LiDAR point pseudo-labels generated from:

- AGHRI 2D human bounding boxes.
- AGHRI 3D human bounding boxes.
- Calibrated fisheye camera projections.
- Human segmentation masks generated using [SAM 2](https://github.com/facebookresearch/sam2).

### Released Pseudo-Labels

The published training-split pseudo-labels are available in the [AGHRI SAM 2 Pseudo-Label Record](https://zenodo.org/records/25765867).

Extract the `.npz` files directly into the following directory, as required by the canonical pretraining configurations:

```text
Pretrain/data/aghri_sam2_labels_v1/
```

The pseudo-label loader checks the scan token and original point count of each file before using its semantic labels.

### Point-Level Semantic Label Generation

The pseudo-label generation script is available in [`Pretrain/tools/aghri_image_labels/generate.py`](../../../Pretrain/tools/aghri_image_labels/generate.py).

The 2D human bounding boxes are used as prompts for SAM 2 to generate human segmentation masks.

The point-level semantic labels are assigned according to the following rules:

| Point Label | Semantic Category | Assignment Rule |
| --- | --- | --- |
| `1` | Human | The point lies inside a 3D human bounding box and projects into an accepted SAM 2 human mask in at least one of the three cameras. |
| `0` | Background | The point lies outside every 3D human bounding box expanded by 0.2 m and has no accepted human-mask hit. |
| `−1` | Ignore | Remaining or conflicting evidence, including points near bounding box boundaries. |

### Pseudo-Label Generation Parameters

The original pseudo-label generation settings include:

| Parameter | Value |
| --- | ---: |
| Minimum SAM 2 Predicted Mask-Quality Score | 0.5 |
| 2D Bounding Box Prompt Padding | 6 pixels |
| Visibility/Depth Tolerance | 0.3 m |
| 3D Bounding Box Expansion for Background Assignment | 0.2 m |

A SAM 2 mask is accepted when its predicted mask-quality score is at least 0.5. This score represents the predicted mask quality rather than a point-level human probability.

The original generation parameters are recorded in the archived `run_config.json`.

For auxiliary point-level semantic supervision, points labelled `−1` are ignored. For semantic voxel masking, both background (`0`) and ignored (`−1`) points are assigned to the `other` group.

A single accepted human-labelled point is sufficient to assign its occupied voxel to the human-priority group.

### Pseudo-Label Statistics and Validation

The training pseudo-label review was conducted on 10,706 LiDAR scans containing a total of 99,245,042 points.

| Semantic Category | Number of Points |
| --- | ---: |
| Human | 2,102,347 |
| Background | 91,988,438 |
| Ignore | 5,154,257 |
| **Total** | **99,245,042** |

The label review identified the following:

- No scan token alignment issues.
- No point count mismatches.
- No invalid semantic label values.
- 239 scans containing zero human-labelled points.

These labels are weak semantic pseudo-labels rather than manually annotated point-level ground truth. The review verifies label alignment, validity and coverage, but does not measure point-level semantic accuracy against manual annotations.

The corresponding review and projection audit scripts are available in the repository:

- [Pseudo-Label Review Script](../../../Pretrain/tools/aghri_image_labels/review.py)
- [Zero-Label Projection Audit](../../../Pretrain/tools/aghri_image_labels/audit_zero_label_projection.py)

### Regenerating Pseudo-Labels

Before regenerating the pseudo-labels, prepare the converted AGHRI dataset and the corresponding fisheye camera–LiDAR training PKL.

The original dataset directory provided through `--source-root` must contain the following files:

```text
split_lists/{train,val,test}.txt
dataset_part*/<scene>/annotations/<fisheye-camera>_ann.json
```

The [annotation resolver](../../../Pretrain/tools/aghri_image_labels/annotations.py) uses these files to associate the original 2D human bounding boxes with the converted dataset frames.

Install the separate SAM 2 environment using [`setup_local_sam2.sh`](../../../Pretrain/tools/aghri_image_labels/setup_local_sam2.sh).

Run the following commands from the repository root, replacing the path variables according to your local installation.

#### Environment Setup

```bash
export AGHRI_TRAIN_PKL=/path/to/fisheye_lidar/pkls/aghri_fisheye_lidar_infos_train.pkl
export AGHRI_CONVERTED_ROOT=/path/to/AGHRI_nuScenes_camera_lidar_full
export AGHRI_RAW_ROOT=/path/to/AGHRI_source_with_2D_annotations
export AGHRI_IMAGE_LABEL_ROOT=/path/to/label_work
export AGHRI_SAM2_VENV=/path/to/sam2_environment
bash Pretrain/tools/aghri_image_labels/setup_local_sam2.sh
export AGHRI_LABEL_ROOT="$AGHRI_IMAGE_LABEL_ROOT"
export SAM_PYTHON="$AGHRI_SAM2_VENV/bin/python"
```

#### Point-Level Pseudo-Label Generation

```bash
"$SAM_PYTHON" Pretrain/tools/aghri_image_labels/generate.py \
  --ann-file "$AGHRI_TRAIN_PKL" \
  --data-root "$AGHRI_CONVERTED_ROOT" \
  --source-root "$AGHRI_RAW_ROOT" \
  --checkpoint "$AGHRI_LABEL_ROOT/sam2.1_hiera_tiny.pt" \
  --out-dir "$AGHRI_LABEL_ROOT/train_sam2_2dbox_v1" \
  --limit 0 --max-overlay-scans 24 --min-mask-quality 0.5
```

#### Pseudo-Label Review

```bash
"$SAM_PYTHON" Pretrain/tools/aghri_image_labels/review.py \
  --ann-file "$AGHRI_TRAIN_PKL" \
  --data-root "$AGHRI_CONVERTED_ROOT" \
  --label-dir "$AGHRI_LABEL_ROOT/train_sam2_2dbox_v1" \
  --expected 10706
```

Use `--expected 10706` only when using the same training PKL as the released pseudo-label archive.

The separately generated test-scan pseudo-labels used for semantic masking visualisations are visualisation inputs only. They are not used as training supervision or downstream detection ground truth.

## Semantic Pretraining Methods

The canonical pretraining configurations are available in [`Pretrain/configs/aghri/`](../../../Pretrain/configs/aghri/).

All experiments use the following pretraining settings:

| Parameter | Value |
| --- | ---: |
| Pretraining Epochs | 50 |
| LiDAR Voxel Masking Ratio | 70% |
| Image Masking Ratio | 75% |

The camera views and downstream detector settings are shared across all methods.

### Semantic Methods and Parameters

| Method | Semantic Masking | Point-Level Semantic Supervision |
| --- | --- | --- |
| `original` | Uniform random masking | None |
| `semantic_masking` | Human/other weights: **0.10 / 1.20** | None |
| `decoder_semantic` | Uniform random masking | Binary decoder-side semantic head, loss weight **2.0**, ignoring −1 |
| `post_mmim_semantic` | Uniform random masking | Binary post-MMIM semantic head, loss weight **2.0**, ignoring −1 |
| `semantic_masking_decoder_combined` | Human/other weights: **0.10 / 1.20** | Binary decoder-side semantic head, loss weight **2.0**, ignoring −1 |

### Semantic Priority Groups

The semantic masking method assigns occupied LiDAR voxels to two priority groups.

| Priority Group | Description | Masking Weight |
| --- | --- | ---: |
| Human | Occupied voxels containing at least one accepted human-labelled point. | 0.10 |
| Other | Remaining occupied voxels, including background and ignored points. | 1.20 |

The lower human masking weight reduces the likelihood of human-priority voxels being selected for masking relative to other occupied voxels, while maintaining the overall LiDAR voxel masking ratio of 70%.

The auxiliary binary semantic head is used exclusively during pretraining and is not part of the downstream human detection model.

## Experimental Results

### Held-Out Test Results

The following table presents the downstream human detection results on the held-out AGHRI test split.

The selected camera–LiDAR fusion detector checkpoint for each SemUniM2AE experimental setting was evaluated on the AGHRI test split.

| Pretraining Method / Model | Fusion / Test Job IDs | Selected Fusion Epoch | AGHRI mAP (%) ↑ | mATE ↓ | mASE ↓ | mAVE (Secondary) ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AGHRI-BEVFusion D-F4 Comparator | — | — | 95.75 | 0.1126 | 0.3117 | 0.6526 |
| Original UniM²AE | 32519 / 32683 | 1 | 97.64 | 0.0816 | 0.3323 | 0.6435 |
| Semantic Masking (0.10 / 1.20) | 34133 / 34986 | 7 | 97.99 | **0.0748** | 0.2981 | 0.6540 |
| Decoder-Side Supervision (2.0) | 36406 / 36407 | 8 | 98.08 | 0.0769 | 0.2953 | **0.6342** |
| Post-MMIM Supervision (2.0) | 36909 / 36910 | 7 | 97.88 | 0.0854 | 0.2944 | 0.6415 |
| Combined Method | 36932 / 36933 | 5 | **98.27** | 0.0761 | **0.2878** | 0.6492 |

mAP is reported as a percentage. The remaining error metrics are reported in the evaluator's native units. Higher mAP and lower error values indicate better performance.

### Evaluation Metric

AGHRI mAP is a one-class human detection metric computed using the AGHRI-specific evaluation protocol. It differs from the official ten-class nuScenes mAP.

The AGHRI evaluator treats orientation and velocity errors as secondary diagnostic metrics. AGHRI does not contain nuScenes detection attributes and does not have an official NDS.

### Result Provenance

The AGHRI-BEVFusion D-F4 comparator results are taken from the supplied comparison table. The corresponding original evaluation log was not available in the archived AGHRI-BEVFusion repository copy.

The remaining experimental results were verified against their archived evaluation logs.

The [supplementary ablation note](SUPPLEMENTARY_ABLATIONS.md) records the masking-weight and point-semantic loss-weight sweeps separately from the combined-method result.

## Model Checkpoints

The selected pretraining, LiDAR-only detector and camera–LiDAR fusion detector checkpoints for the combined method are available in the [Zenodo Model Checkpoint Record](https://zenodo.org/records/25769464).

The released archive, `SemUniM2AE_combined_checkpoints.zip`, contains the following checkpoint files for the AGHRI experimental setting:

| Stage | Path Inside the Archive |
| --- | --- |
| Masked Autoencoder Pretraining | `SemUniM2AE_combined_checkpoints/aghri/pretrain/epoch_50.pth` |
| LiDAR-Only Detector Used to Initialise Fusion | `SemUniM2AE_combined_checkpoints/aghri/lidar/best_aghri_mAP_epoch_2.pth` |
| Evaluated Camera–LiDAR Fusion Detector | `SemUniM2AE_combined_checkpoints/aghri/fusion/best_aghri_mAP_epoch_5.pth` |

The checkpoint archive contains the selected weights for the **combined method only**. Checkpoints corresponding to all individual ablation experiments are not included in this release.

## Semantic Masking Visualisation

The figure below illustrates the human-aware semantic masking and reconstruction workflow on an AGHRI test-split sample from `aghri-scene-0064`.

The visualisation was generated using the semantic-masking-only pretraining checkpoint.

<p align="center">
  <img src="../../../Pretrain/viz/aghri/semantic_masking/test/figures/priority_masking_aghri-scene-0064_630922f2.png"
       alt="AGHRI human-priority voxel masking and reconstruction"
       width="760">
</p>

<p align="center">
  <em>Figure 1. Human-aware LiDAR voxel masking and reconstruction on AGHRI.</em>
</p>

The four panels illustrate:

1. Input LiDAR point cloud.
2. Occupied voxel semantic priority groups.
3. Masked and unmasked occupied voxels.
4. Reconstructed LiDAR points.

The semantic priority and masking panels represent occupied voxel centres, while the input and reconstruction panels represent individual LiDAR points.

### Voxel Masking Statistics

The associated [visualisation metadata](../../../Pretrain/viz/aghri/semantic_masking/test/metadata/priority_masking_aghri-scene-0064_630922f2.json) records the following voxel masking statistics:

| Metric | Number of Voxels |
| --- | ---: |
| Total Occupied Voxels | 2,032 |
| Human-Priority Voxels | 19 |
| Other Voxels | 2,013 |
| Masked Human-Priority Voxels | 1 |
| Masked Other Voxels | 1,421 |
| Total Masked Voxels | 1,422 |

The total masking ratio is approximately 70%.

These statistics refer to occupied LiDAR voxels rather than image pixels.

The figure illustrates the semantic masking and reconstruction process. It does not measure downstream detection performance or pseudo-label accuracy.

Additional visualisations are available in the [AGHRI Visualisation Folder](../../../Pretrain/viz/aghri/semantic_masking/test/figures/).

The visualisation entry point is [`visualize_aghri_semantic_masking.py`](../../../Pretrain/tools/visualize_aghri_semantic_masking.py).

Refer to the [Experiment Guide](../README.md#masking-figures) for the corresponding Slurm visualisation command.

## Training and Evaluation

### Running Complete Experiments

From the repository root on the configured cluster, the complete semantic pretraining and downstream detection pipeline can be submitted using the following commands:

```bash
bash slurm/submit_semantic_chain.sh aghri semantic_masking v1
bash slurm/submit_semantic_chain.sh aghri semantic_masking_decoder_combined v1
```

Each experiment follows the same five-stage training pipeline:

1. Masked autoencoder pretraining.
2. Checkpoint conversion.
3. LiDAR-only detector training.
4. Camera–LiDAR fusion detector training.
5. Full validation.

Use a new run tag for each experiment to prevent conflicts with existing output directories.

The default experiment pipeline concludes with full validation. The held-out test results reported above were obtained through separate final test evaluations of the selected fusion checkpoints.

The default training pipeline does not evaluate the held-out test split.

The [Experiment Guide](../README.md) provides the remaining semantic pretraining method identifiers and experiment-stage output paths.

For complete training and evaluation commands outside Slurm, refer to the [Direct Commands Guide](../DIRECT_COMMANDS.md).

## Citation

If you use the AGHRI experimental setting or its associated resources in your research, please cite:

- [Semantics-Guided Multimodal Masked Autoencoder Pretraining for 3D BEV Object Detection](https://arxiv.org/abs/2605.25262)
- [Original UniM²AE Paper](https://doi.org/10.1007/978-3-031-72670-5_17)
- [AGHRI Dataset Paper](https://doi.org/10.1016/j.compag.2026.112705)
- [AGHRI Dataset](https://doi.org/10.24385/lincoln.32982638)

If using the released pseudo-labels or model checkpoints, please also cite the corresponding Zenodo records:

- [AGHRI SAM 2 Point Pseudo-Labels](https://zenodo.org/records/25765867)
- [Selected Combined-Method Checkpoints](https://zenodo.org/records/25769464)

