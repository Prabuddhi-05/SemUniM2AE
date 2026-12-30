# nuScenes Mini – All-Class Experiments

This experimental setting evaluates semantic guidance during multimodal masked autoencoder pretraining for downstream 3D object detection across all ten standard nuScenes detection classes.

**[Project Overview](../../../README.md) | [Experiment Guide](../README.md) | [Direct Commands Guide](../DIRECT_COMMANDS.md)**

## Dataset and Detection Task

The experiments use the [nuScenes mini dataset](https://www.nuscenes.org/nuscenes), with the standard ten-class downstream detection setting.

| Dataset Property | Description |
| --- | --- |
| Training Scans | 323 |
| Validation Scans | 81 |
| Camera Input | Six synchronised camera views |
| LiDAR Input | One keyframe and nine additional sweeps |
| Detection Classes | Ten standard nuScenes object categories |
| Point-Level Semantic Labels | 32-class nuScenes LiDARSeg annotations |

Points without a valid semantic target are ignored by the auxiliary point-level semantic loss.

The dataset is not distributed with this repository.

The canonical pretraining configurations are available in [`Pretrain/configs/nuscenes_all/`](../../../Pretrain/configs/nuscenes_all/). The downstream LiDAR-only and camera–LiDAR fusion detector configurations are selected by [`slurm/semantic_run.sh`](../../../slurm/semantic_run.sh).

## Semantic Pretraining Methods

All experiments use the following pretraining settings:

| Parameter | Value |
| --- | ---: |
| Pretraining Epochs | 200 |
| LiDAR Voxel Masking Ratio | 70% |
| Image Masking Ratio | 75% |

### Semantic Methods and Parameters

| Method | Semantic Masking | Point-Level Semantic Supervision |
| --- | --- | --- |
| `original` | Uniform random masking | None |
| `semantic_masking` | High/medium/low/background weights: **0.75 / 0.95 / 1.05 / 1.20** | None |
| `decoder_semantic` | Uniform random masking | 32-class decoder-side semantic head, loss weight **0.25** |
| `post_mmim_semantic` | Uniform random masking | 32-class post-MMIM semantic head, loss weight **0.25** |
| `semantic_masking_decoder_combined` | Same four semantic priority groups | 32-class decoder-side semantic head, loss weight **0.25** |

A lower semantic masking weight reduces the likelihood of voxels belonging to that group being selected for masking, while maintaining the fixed overall LiDAR voxel masking ratio.

### Semantic Priority Groups

The semantic masking method maps nuScenes LiDARSeg IDs into four priority groups based on their relevance to the downstream detection task.

| Priority Group | Semantic Classes and LiDARSeg IDs | Masking Weight |
| --- | --- | ---: |
| High | Pedestrian (2, 3, 4, 6), construction vehicle (18), car (17) | 0.75 |
| Medium | Motorcycle (21), truck (23), bus (15, 16), traffic cone (12), barrier (9) | 0.95 |
| Low | Trailer (22), bicycle (14) | 1.05 |
| Background/Other | All remaining LiDARSeg IDs | 1.20 |

A single point belonging to a higher-priority semantic class is sufficient to assign its occupied voxel to that priority group.

The total LiDAR voxel masking ratio remains 70%, regardless of the semantic priority weights.

Refer to the [combined-method configuration](../../../Pretrain/configs/nuscenes_all/nuscenes_all_semantic_masking_decoder_combined.py) for the exact semantic ID mappings and the [workshop paper](https://arxiv.org/abs/2605.25262) for the motivation behind the semantic masking strategy.

## Experimental Results

### Mini Validation Results

The following table presents the downstream detection results on the nuScenes mini validation split.

The first four experiments correspond to the historical runs reported in the workshop paper. The combined method is an additional experiment completed later using the unified repository and was not reported in the original workshop paper.

| Pretraining Method | mAP (%) ↑ | NDS (%) ↑ | mATE ↓ | mASE ↓ | mAOE ↓ | mAVE ↓ | mAAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Random Masking | 24.72 | 31.41 | 0.5682 | 0.5373 | 1.2709 | 0.6455 | 0.3436 |
| Semantic Masking | 26.21 | 33.07 | 0.5054 | 0.5089 | 1.1032 | 0.6555 | 0.3342 |
| Decoder-Side Supervision | 26.11 | **34.63** | 0.4802 | 0.5033 | 1.1235 | 0.5614 | 0.2976 |
| Post-MMIM Supervision | 26.09 | 32.96 | 0.4821 | 0.5203 | 1.0509 | 0.6845 | 0.3217 |
| Combined Method (Later Run) | **26.46** | 32.39 | 0.5362 | 0.5542 | 0.9778 | 0.7034 | 0.3130 |

mAP and NDS are reported as percentages. The remaining error metrics are reported in the evaluator's native units. Higher mAP and NDS values and lower error values indicate better performance.

The [supplementary ablation note](SUPPLEMENTARY_ABLATIONS.md) records the historical semantic-loss weight sweeps and class-targeted reconstruction measurements separately from the later combined-method result.

### Combined-Method Experiment Details

The later combined-method experiment was conducted using the following training stages and selected checkpoints.

| Stage | Job ID | Epoch / Evaluation Details |
| --- | --- | --- |
| Masked Autoencoder Pretraining | `38228` | 200 epochs |
| LiDAR-Only Detector Training | `38374` | Selected checkpoint: epoch 20 |
| Camera–LiDAR Fusion Detector Training | `38375` | Selected checkpoint: epoch 9 |
| Final Validation | `38376` | Complete 81-scan mini validation split |

The training-time validation mAP at epoch 9 was 0.2636. The separate final validation evaluation returned an mAP of **0.2646**.

## Model Checkpoints

The selected pretraining, LiDAR-only detector and camera–LiDAR fusion detector checkpoints for the combined method are available in the [Zenodo Model Checkpoint Record](https://zenodo.org/records/25769464).

The released archive, `SemUniM2AE_combined_checkpoints.zip`, contains the following checkpoint files for the nuScenes mini all-class setting:

| Stage | Path Inside the Archive |
| --- | --- |
| Masked Autoencoder Pretraining | `SemUniM2AE_combined_checkpoints/nuscenes_all/pretrain/epoch_200.pth` |
| LiDAR-Only Detector Used to Initialise Fusion | `SemUniM2AE_combined_checkpoints/nuscenes_all/lidar/epoch_20.pth` |
| Evaluated Camera–LiDAR Fusion Detector | `SemUniM2AE_combined_checkpoints/nuscenes_all/fusion/epoch_9.pth` |

The checkpoint archive contains the selected weights for the **combined method only**. Checkpoints corresponding to the four individual methods are not included in this release.

## Semantic Masking Visualisation

The figure below illustrates the semantic masking and reconstruction workflow for the nuScenes mini all-class setting.

<p align="center">
  <img src="../../../Pretrain/viz/nuscenes_all/semantic_masking/historical_mini_validation/figures/representative_sample_35_2x2.png"
       alt="nuScenes mini all-class semantic priority groups and masking"
       width="760">
</p>

<p align="center">
  <em>Figure 1. Semantic-guided LiDAR voxel masking and reconstruction on nuScenes mini (all classes).</em>
</p>

The four panels illustrate:

1. Input LiDAR point cloud.
2. Occupied voxel semantic priority groups.
3. Masked and unmasked occupied voxels.
4. Reconstructed LiDAR points.

The semantic priority and masking panels represent occupied voxel centres, while the input and reconstruction panels represent individual LiDAR points.

This figure is a historical nuScenes mini validation visualisation of the semantic masking workflow. It does not represent a detection result or the later combined-method experiment.

Four additional selected visualisations are available in the [Visualisation Folder](../../../Pretrain/viz/nuscenes_all/semantic_masking/historical_mini_validation/figures/).

The current visualisation entry point is [`visualize_semantic_masking.py`](../../../Pretrain/tools/visualize_semantic_masking.py).

Refer to the [Experiment Guide](../README.md#masking-figures) for the corresponding Slurm visualisation command.

## Training and Evaluation

### Running Complete Experiments

From the repository root on the configured cluster, the complete semantic pretraining and downstream detection pipeline can be submitted using the following commands:

```bash
bash slurm/submit_semantic_chain.sh nuscenes_all semantic_masking v1
bash slurm/submit_semantic_chain.sh nuscenes_all semantic_masking_decoder_combined v1
```

Each experiment follows the same five-stage training pipeline:

1. Masked autoencoder pretraining.
2. Checkpoint conversion.
3. LiDAR-only detector training.
4. Camera–LiDAR fusion detector training.
5. Full validation.

Use a new run tag for each experiment to prevent conflicts with existing output directories.

### Running Individual Stages

Individual training stages can be executed using [`slurm/semantic_stage.sh`](../../../slurm/semantic_stage.sh).

For complete training and evaluation commands within the installed environment, refer to the [Direct Commands Guide](../DIRECT_COMMANDS.md).

## Citation

If you use the nuScenes mini all-class experimental setting or its associated resources in your research, please cite:

- [Semantics-Guided Multimodal Masked Autoencoder Pretraining for 3D BEV Object Detection](https://arxiv.org/abs/2605.25262)
- [Original UniM²AE Paper](https://doi.org/10.1007/978-3-031-72670-5_17)
- [nuScenes Dataset](https://www.nuscenes.org/nuscenes)

