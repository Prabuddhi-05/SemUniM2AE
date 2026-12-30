# nuScenes Mini – All-Class Supplementary Ablation Experiments

This document presents the individual historical pretraining experiments, auxiliary semantic loss-weight ablations and class-targeted reconstruction experiments conducted on the nuScenes mini all-class setting.

All experiments use the complete nuScenes mini split, consisting of 323 training scans and 81 validation scans, with all ten standard nuScenes detection classes.

The later combined semantic masking and decoder-side supervision experiment is described in the [nuScenes Mini All-Class Experiment Guide](README.md).

**[Project Overview](../../../README.md) | [All-Class Experiment Guide](README.md) | [Experiment Guide](../README.md)**

## Individual Semantic Pretraining Methods

The following table presents the results of the four individual pretraining methods reported in the original workshop material.

| Pretraining Method | Validation mAP (%) ↑ | NDS (%) ↑ | mATE ↓ | mASE ↓ | mAOE ↓ | mAVE ↓ | mAAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Random Masking | 24.72 | 31.41 | 0.5682 | 0.5373 | 1.2709 | 0.6455 | 0.3436 |
| Class-Aware Semantic Masking (0.75 / 0.95 / 1.05 / 1.20) | **26.21** | 33.07 | 0.5054 | 0.5089 | 1.1032 | 0.6555 | 0.3342 |
| Decoder-Side Semantic Supervision (0.25) | 26.11 | **34.63** | 0.4802 | 0.5033 | 1.1235 | 0.5614 | 0.2976 |
| Post-MMIM Semantic Supervision (0.25) | 26.09 | 32.96 | 0.4821 | 0.5203 | 1.0509 | 0.6845 | 0.3217 |

Among the individual pretraining methods, class-aware semantic masking achieved the highest validation mAP of **26.21%**, while decoder-side semantic supervision achieved the highest NDS of **34.63%**.

## Auxiliary Semantic Loss Weight Sweep

The semantic loss-weight experiments investigate the influence of different auxiliary point-level semantic supervision weights on downstream 3D object detection performance.

Two semantic supervision positions are evaluated:

| Semantic Supervision Branch | Position |
| --- | --- |
| Decoder-Side Supervision | After the LiDAR reconstruction decoder. |
| Post-MMIM Supervision | After MMIM and before the LiDAR reconstruction decoder. |

### Mini Validation Results

| Semantic Supervision Branch | Semantic Loss Weight | Evaluation Job ID | Validation mAP (%) ↑ | NDS (%) ↑ | mATE ↓ | mASE ↓ | mAOE ↓ | mAVE ↓ | mAAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Post-MMIM | 0.25 | 10512 | **26.09** | **32.96** | 0.4821 | 0.5203 | 1.0509 | 0.6845 | 0.3217 |
| Post-MMIM | 0.50 | 10699 | 25.61 | 29.03 | 0.6265 | 0.6412 | 1.0368 | 0.6551 | 0.4545 |
| Post-MMIM | 1.00 | 10701 | 24.73 | 29.96 | 0.5175 | 0.5376 | 1.2040 | 0.8263 | 0.3585 |
| Decoder-Side | 0.25 | 10715 | **26.11** | **34.63** | 0.4802 | 0.5033 | 1.1235 | 0.5614 | 0.2976 |
| Decoder-Side | 1.00 | 10716 | 25.59 | 32.35 | 0.5507 | 0.5535 | 1.1690 | 0.6169 | 0.3236 |
| Decoder-Side | 2.00 | 10705 | 24.97 | 31.61 | 0.5884 | 0.5526 | 1.0738 | 0.6233 | 0.3235 |

A semantic loss weight of **0.25** achieved the highest validation mAP and NDS for both decoder-side and post-MMIM semantic supervision.

### Summary of Semantic Loss Weight Ablations

| Semantic Supervision Branch | Best-Performing Loss Weight | Validation mAP (%) | NDS (%) |
| --- | ---: | ---: | ---: |
| Decoder-Side Supervision | 0.25 | 26.11 | 34.63 |
| Post-MMIM Supervision | 0.25 | 26.09 | 32.96 |

## Class-Targeted Reconstruction Experiments

Before defining the four semantic masking priority groups, class-targeted reconstruction experiments were conducted to investigate class-specific masking frequencies and reconstruction performance.

The following table presents the recorded masking statistics, reconstruction metrics and final semantic masking priority assignments for the ten nuScenes detection classes.

### Class-Specific Masking and Reconstruction Statistics

| Class | LiDARSeg IDs | Average Masked (%) | Highest Masked (%) / Sample Index | Chamfer dst ↓ | Chamfer src ↓ | Occupancy Accuracy ↑ | Final Priority / Weight |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| Car | 17 | 4.845081 | 18.7401 / 132 | 0.181647 | 0.436208 | 0.977032 | High / 0.75 |
| Truck | 23 | 1.174171 | 5.21783 / 185 | 0.181256 | 0.434774 | 0.977436 | Medium / 0.95 |
| Barrier | 9 | 0.846803 | 7.50383 / 20 | 0.182271 | 0.434331 | 0.977185 | Medium / 0.95 |
| Pedestrian | 2, 3, 4, 6 | 0.844088 | 3.76802 / 46 | 0.180714 | 0.438906 | 0.977074 | High / 0.75 |
| Bus | 15, 16 | 0.671392 | 7.92468 / 153 | 0.180607 | 0.437096 | 0.977038 | Medium / 0.95 |
| Construction Vehicle | 18 | 0.417989 | 5.58069 / 152 | 0.180739 | 0.437317 | 0.976535 | High / 0.75 |
| Trailer | 22 | 0.146793 | 1.5245 / 82 | 0.178449 | 0.433590 | 0.976840 | Low / 1.05 |
| Traffic Cone | 12 | 0.121878 | 1.18649 / 36 | 0.181641 | 0.435008 | 0.976332 | Medium / 0.95 |
| Motorcycle | 21 | 0.121642 | 2.36637 / 258 | 0.179613 | 0.436273 | 0.976579 | Medium / 0.95 |
| Bicycle | 14 | 0.049662 | 0.87627 / 77 | 0.179253 | 0.434264 | 0.977334 | Low / 1.05 |

### Final Semantic Priority Groups

The final semantic masking strategy uses the following four priority groups:

| Priority Group | Semantic Classes / LiDARSeg IDs | Masking Weight |
| --- | --- | ---: |
| High | Pedestrian, construction vehicle, car | 0.75 |
| Medium | Motorcycle, truck, bus, traffic cone, barrier | 0.95 |
| Low | Trailer, bicycle | 1.05 |
| Background/Other | LiDARSeg IDs 0, 1, 5, 7, 8, 10, 11, 13, 19, 20 and 24–31 | 1.20 |

Further details on the final semantic priority assignments and pretraining configurations are available in the [All-Class Experiment Guide](README.md).

### Reconstruction Metrics

The reconstruction experiments report directional Chamfer reconstruction errors and voxel occupancy accuracy.

| Metric | Description |
| --- | --- |
| Chamfer dst | Measures the distance from ground-truth points to their nearest predicted points. |
| Chamfer src | Measures the distance from predicted points to their nearest ground-truth points. |
| Occupancy Accuracy | Measures the accuracy of the model's voxel occupancy predictions. Higher values indicate more accurate predictions. |

The Chamfer loss implementation sums squared coordinate differences in normalised voxel space. Consequently, the reported Chamfer values do not represent metre-scale reconstruction errors.

These class-targeted reconstruction experiments provide reconstruction diagnostics rather than per-class downstream detection AP values.

The results do not constitute a statistical test of the final semantic masking weights.

## Evaluation Notes

- All downstream detection experiments evaluate the ten standard nuScenes detection classes.
- All detection results are reported on the complete 81-scan nuScenes mini validation split, rather than the full nuScenes dataset or its test split.
- mAP and NDS are reported as percentages.
- Detection error metrics are reported in the evaluator's native units.
- Higher mAP, NDS and occupancy accuracy values and lower error values indicate better performance.
- Bold values in the semantic loss-weight ablation table indicate the highest recorded mAP and NDS within each semantic supervision branch.
- The later combined semantic masking and decoder-side supervision experiment is reported separately in the [All-Class Experiment Guide](README.md).

