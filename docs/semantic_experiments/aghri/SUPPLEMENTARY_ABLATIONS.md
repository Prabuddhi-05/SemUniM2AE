# AGHRI – Supplementary Semantic Ablation Experiments

This document presents supplementary ablation experiments investigating the influence of semantic masking weights and auxiliary point-level semantic loss weights on downstream 3D human detection performance.

The [AGHRI Experiment Guide](README.md) presents the selected individual semantic pretraining methods and the later combined method.

**[Project Overview](../../../README.md) | [AGHRI Experiment Guide](README.md) | [Experiment Guide](../README.md)**

## Semantic Masking Weight Sweep

The semantic masking weight experiments investigate the effect of different human-priority masking weights while maintaining a fixed total LiDAR voxel masking ratio of 70%.

The occupied LiDAR voxels are assigned to two semantic priority groups:

| Priority Group | Description |
| --- | --- |
| Human | Occupied voxels containing at least one accepted human-labelled point. |
| Other | Remaining occupied voxels, including background and ignored pseudo-labels. |

Background and ignored pseudo-labels are assigned to the `other` group for semantic voxel masking only.

A lower human masking weight reduces the likelihood of human-priority voxels being selected for masking relative to other occupied voxels.

### Held-Out Test Results

| Human / Other Weight | Pretraining / Conversion / LiDAR Job IDs | Fusion / Test Job IDs | Selected Fusion Epoch | AGHRI mAP (%) ↑ | mATE ↓ | mASE ↓ | mAVE (Secondary) ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.00 / 1.20 | 33957 / 34031 / 34032 | 34433 / 34434 | 2 | 97.20 | 0.0762 | 0.3182 | 0.6477 |
| 0.75 / 1.20 | 33958 / 34033 / 34034 | 34435 / 34436 | 7 | 97.91 | 0.0745 | 0.2966 | 0.6961 |
| 0.50 / 1.20 | 33959 / 34035 / 34122 | 34185 / 34190 | 4 | 96.12 | 0.0833 | 0.2920 | 0.6448 |
| 0.25 / 1.20 | 34124 / 34125 / 34126 | 34437 / 34438 | 2 | 97.20 | 0.0790 | 0.3033 | 0.6453 |
| 0.10 / 1.20 | 34127 / 34128 / 34129 | 34133 / 34986 | 7 | **97.99** | 0.0748 | 0.2981 | 0.6540 |
| 0.00 / 1.20 | 34136 / 34131 / 34132 | 34439 / 34440 | 3 | 96.68 | 0.1041 | 0.3034 | 0.6404 |

Among the evaluated masking-weight configurations, the human/other weight combination of **0.10 / 1.20** achieved the highest recorded test mAP of **97.99%**.

## Auxiliary Semantic Loss Weight Sweep

The auxiliary semantic loss weight experiments investigate the influence of different point-level semantic supervision weights on downstream detection performance.

All experiments retain random LiDAR voxel masking and vary the weight of the binary human/background point-level semantic loss. Points labelled `−1` are ignored by the auxiliary semantic loss.

Two semantic supervision positions are evaluated:

| Semantic Supervision Branch | Position |
| --- | --- |
| Decoder-Side Supervision | After the LiDAR reconstruction decoder. |
| Post-MMIM Supervision | After MMIM and before the LiDAR reconstruction decoder. |

For each experiment, the fusion detector checkpoint is selected using validation performance and subsequently evaluated on the AGHRI test split.

### Held-Out Test Results

| Semantic Supervision Branch | Semantic Loss Weight | Fusion / Test Job IDs | Selected Fusion Epoch | AGHRI mAP (%) ↑ | mATE ↓ | mASE ↓ | mAVE (Secondary) ↓ |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Decoder-Side | 0.25 | 34142 / 34987 | 7 | 97.67 | 0.0819 | **0.2895** | 0.6432 |
| Decoder-Side | 0.50 | 36402 / 36403 | 10 | 97.62 | 0.0798 | 0.2943 | 0.6431 |
| Decoder-Side | 1.00 | 35002 / 35003 | 8 | 97.99 | 0.0806 | 0.3007 | 0.6429 |
| Decoder-Side | 2.00 | 36406 / 36407 | 8 | **98.08** | **0.0769** | 0.2953 | **0.6342** |
| Post-MMIM | 0.25 | 34147 / 34988 | 10 | 97.56 | **0.0775** | 0.3047 | **0.6382** |
| Post-MMIM | 0.50 | 35007 / 35008 | 7 | 97.67 | 0.0839 | **0.2905** | 0.6409 |
| Post-MMIM | 1.00 | 36907 / 36908 | 4 | 97.84 | 0.0780 | 0.3088 | 0.6496 |
| Post-MMIM | 2.00 | 36909 / 36910 | 7 | **97.88** | 0.0854 | 0.2944 | 0.6415 |

A semantic loss weight of **2.00** achieved the highest recorded test mAP for both decoder-side and post-MMIM semantic supervision.

The decoder-side supervision method achieved a test mAP of **98.08%**, while the post-MMIM supervision method achieved **97.88%**. The best-performing loss weights vary across the remaining error metrics.

## Summary of Ablation Results

The following table summarises the configurations achieving the highest recorded test mAP within each ablation experiment.

| Ablation Experiment | Parameter Configuration | AGHRI mAP (%) |
| --- | --- | ---: |
| Semantic Masking | Human/other masking weights: 0.10 / 1.20 | 97.99 |
| Decoder-Side Semantic Supervision | Semantic loss weight: 2.00 | 98.08 |
| Post-MMIM Semantic Supervision | Semantic loss weight: 2.00 | 97.88 |

The corresponding individual semantic pretraining configurations and the later combined method are described in the [AGHRI Experiment Guide](README.md).

## Evaluation Notes

- AGHRI mAP is computed for the single `human` detection class using the AGHRI-specific evaluation protocol.
- mAP is reported as a percentage, while the error metrics are reported in the evaluator's native units.
- Higher mAP and lower error values indicate better performance.
- Velocity error is treated as a secondary diagnostic metric.
- The reported ablation results describe performance on the AGHRI test split. They should be interpreted in accordance with the experimental hyperparameter selection protocol.
- Bold values in the auxiliary semantic loss-weight table indicate the best recorded results within each semantic supervision branch.

