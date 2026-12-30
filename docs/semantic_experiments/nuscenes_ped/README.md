# nuScenes Mini – Pedestrian-Only Experiments

This experimental setting evaluates semantic guidance during multimodal masked autoencoder pretraining for downstream 3D pedestrian detection.

**[Project Overview](../../../README.md) | [Experiment Guide](../README.md) | [Direct Commands Guide](../DIRECT_COMMANDS.md)**

## Dataset and Detection Task

The experiments use the complete [nuScenes mini dataset](https://www.nuscenes.org/nuscenes), with pedestrian as the only downstream detection class.

| Dataset Property | Description |
| --- | --- |
| Training Scans | 323 |
| Validation Scans | 81 |
| Camera Input | Six synchronised camera views |
| LiDAR Input | One keyframe and nine additional sweeps during pretraining |
| Detection Classes | Pedestrian only |
| Point-Level Semantic Labels | Binary labels derived from nuScenes LiDARSeg annotations |

This experimental setting retains the complete nuScenes mini split rather than using a subset containing only pedestrian-positive scans.

All training and validation scans, camera views and non-pedestrian scene content are retained. Scans without pedestrians provide negative examples, while the downstream detector predicts only the `pedestrian` class.

The complete dataset split and semantic class mappings are defined in [`Pretrain/configs/nuscenes_ped/`](../../../Pretrain/configs/nuscenes_ped/). No separate camera or LiDAR data files are copied for this experimental setting.

### Point-Level Semantic Labels

For the semantic pretraining methods, the original keyframe nuScenes LiDARSeg labels are mapped to binary semantic targets.

| Point Label | Semantic Category | Description |
| --- | --- | --- |
| `1` | Pedestrian | Points with nuScenes LiDARSeg IDs 2, 3, 4 and 6. |
| `0` | Other/Background | All other valid semantic points. |
| `−1` | Ignore | Unlabelled sweep points and ignored or noise points. |

Points labelled `−1` are excluded from the auxiliary point-level semantic loss.

For semantic voxel masking, occupied voxels without a labelled pedestrian point are assigned to the `other` group. This also includes voxels containing sweep points without semantic labels.

## Semantic Pretraining Methods

The four individual experiments and the later combined experiment use the following pretraining settings:

| Parameter | Value |
| --- | ---: |
| Pretraining Epochs | 200 |
| LiDAR Voxel Masking Ratio | 70% |
| Image Masking Ratio | 75% |

### Semantic Methods and Parameters

| Method | Semantic Masking | Point-Level Semantic Supervision |
| --- | --- | --- |
| `original` | Uniform random masking | None |
| `semantic_masking` | Pedestrian/other weights: **0.10 / 1.20** | None |
| `decoder_semantic` | Uniform random masking | Binary decoder-side semantic head, loss weight **2.0**, ignoring −1 |
| `post_mmim_semantic` | Uniform random masking | Binary post-MMIM semantic head, loss weight **2.0**, ignoring −1 |
| `semantic_masking_decoder_combined` | Pedestrian/other weights: **0.10 / 1.20** | Binary decoder-side semantic head, loss weight **2.0**, ignoring −1 |

### Semantic Priority Groups

The semantic masking method assigns occupied LiDAR voxels to two priority groups.

| Priority Group | Description | Masking Weight |
| --- | --- | ---: |
| Pedestrian | Occupied voxels containing at least one labelled pedestrian point. | 0.10 |
| Other | Remaining occupied voxels, including those without valid semantic labels. | 1.20 |

The lower pedestrian masking weight reduces the likelihood of pedestrian-priority voxels being selected for masking, while maintaining the overall LiDAR voxel masking ratio of 70%.

The auxiliary semantic head predicts point-level semantic labels exclusively during pretraining and is not part of the downstream pedestrian-only detector.

## Experimental Results

### Mini Validation Results

The following table presents the selected final downstream detection results on the complete nuScenes mini validation split.

The four individual methods correspond to the second full-validation fusion reruns. The combined method was evaluated through its separate `h010_b120_l2` experiment chain.

| Pretraining Method | Fusion / Evaluation Job IDs | Selected Fusion Epoch | Pedestrian-Only mAP (%) ↑ | ATE ↓ | ASE ↓ | AOE ↓ | AVE ↓ | AAE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Random Masking | 38431 / 38432 | 8 | 5.2 | 0.627 | 0.272 | 1.422 | 0.996 | 0.891 |
| Semantic Masking | 38433 / 38434 | 10 | 8.9 | 0.602 | 0.272 | 1.556 | 1.009 | 0.895 |
| Decoder-Side Supervision | 38435 / 38436 | 6 | 8.2 | **0.582** | 0.278 | 1.496 | 1.004 | 0.900 |
| Post-MMIM Supervision | 38437 / 38438 | 4 | 7.4 | 0.606 | 0.275 | 1.425 | **0.983** | 0.882 |
| Combined Method | 38639 / 38640 | 10 | **10.8** | 0.586 | 0.277 | 1.458 | 1.041 | **0.626** |

Pedestrian-only mAP is reported as a percentage. The remaining error metrics are reported in the evaluator's native units. Higher mAP and lower error values indicate better performance.

### Evaluation Metric

Pedestrian-only mAP is defined as the arithmetic mean of the pedestrian AP values calculated at the four standard nuScenes centre-distance thresholds:

- 0.5 m
- 1.0 m
- 2.0 m
- 4.0 m

Since pedestrian is the only evaluated detection class, the average pedestrian AP corresponds to the one-class mean AP.

The generic nuScenes evaluator also reports a standard ten-class aggregate `mAP`. This aggregate is different from the pedestrian-only mAP reported in the table above.

The combined-method result should therefore be reported as **10.8% pedestrian-only mAP**.

## Model Checkpoints

The selected pretraining, LiDAR-only detector and camera–LiDAR fusion detector checkpoints for the combined method are available in the [Zenodo Model Checkpoint Record](https://zenodo.org/records/25769464).

The released archive, `SemUniM2AE_combined_checkpoints.zip`, contains the following checkpoint files for the nuScenes mini pedestrian-only setting:

| Stage | Path Inside the Archive |
| --- | --- |
| Masked Autoencoder Pretraining | `SemUniM2AE_combined_checkpoints/nuscenes_ped/pretrain/epoch_200.pth` |
| LiDAR-Only Detector Used to Initialise Fusion | `SemUniM2AE_combined_checkpoints/nuscenes_ped/lidar/epoch_19.pth` |
| Evaluated Camera–LiDAR Fusion Detector | `SemUniM2AE_combined_checkpoints/nuscenes_ped/fusion/epoch_10.pth` |

The checkpoint archive contains the selected weights for the **combined method only**. Checkpoints corresponding to the four individual methods are not included in this release.

## Semantic Masking Visualisation

The figure below illustrates the pedestrian-aware semantic masking and reconstruction workflow on a nuScenes mini validation sample from `scene-0103`.

The visualisation was generated using the semantic-masking-only pretraining checkpoint.

<p align="center">
  <img src="../../../Pretrain/viz/nuscenes_ped/semantic_masking/validation/figures/priority_masking_scene-0103_fa65a298.png"
       alt="nuScenes mini pedestrian semantic priority and masking example"
       width="760">
</p>

<p align="center">
  <em>Figure 1. Pedestrian-aware LiDAR voxel masking and reconstruction on nuScenes mini.</em>
</p>

The four panels illustrate:

1. Input LiDAR point cloud.
2. Occupied voxel semantic priority groups.
3. Masked and unmasked occupied voxels.
4. Reconstructed LiDAR points.

The semantic priority and masking panels represent occupied voxel centres, while the input and reconstruction panels represent individual LiDAR points.

### Voxel Masking Statistics

The associated [visualisation metadata](../../../Pretrain/viz/nuscenes_ped/semantic_masking/validation/metadata/priority_masking_scene-0103_fa65a298.json) records the following voxel masking statistics:

| Metric | Number of Voxels |
| --- | ---: |
| Total Occupied Voxels | 7,622 |
| Pedestrian-Priority Voxels | 113 |
| Masked Pedestrian-Priority Voxels | 7 |
| Masked Other Voxels | 5,328 |
| Total Masked Voxels | 5,335 |

The total masking ratio is approximately 70%.

These statistics refer to occupied LiDAR voxels rather than image pixels.

Additional visualisations are available in the [Validation Visualisation Folder](../../../Pretrain/viz/nuscenes_ped/semantic_masking/validation/figures/).

The visualisation entry point is [`visualize_mini_pedestrian_masking.py`](../../../Pretrain/tools/visualize_mini_pedestrian_masking.py).

Refer to the [Experiment Guide](../README.md#masking-figures) for the corresponding Slurm visualisation command.

## Training and Evaluation

### Running Complete Experiments

From the repository root on the configured cluster, the complete semantic pretraining and downstream detection pipeline can be submitted using the following commands:

```bash
bash slurm/submit_semantic_chain.sh nuscenes_ped semantic_masking v1
bash slurm/submit_semantic_chain.sh nuscenes_ped semantic_masking_decoder_combined v1
```

Each experiment follows the same five-stage training pipeline:

1. Masked autoencoder pretraining.
2. Checkpoint conversion.
3. LiDAR-only detector training.
4. Camera–LiDAR fusion detector training.
5. Evaluation on all 81 nuScenes mini validation scans.

Use a new run tag for each experiment to prevent conflicts with existing output directories.

The [Experiment Guide](../README.md) provides the configuration identifiers for all five semantic pretraining methods.

For complete training and evaluation commands outside Slurm, refer to the [Direct Commands Guide](../DIRECT_COMMANDS.md).

## Citation

If you use the nuScenes mini pedestrian-only experimental setting or its associated resources in your research, please cite:

- [Semantics-Guided Multimodal Masked Autoencoder Pretraining for 3D BEV Object Detection](https://arxiv.org/abs/2605.25262)
- [Original UniM²AE Paper](https://doi.org/10.1007/978-3-031-72670-5_17)
- [nuScenes Dataset](https://www.nuscenes.org/nuscenes)
