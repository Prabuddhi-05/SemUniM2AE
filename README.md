# SemUniM2AE

SemUniM2AE extends [UniM²AE](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3274_ECCV_2024_paper.php) by incorporating semantic guidance into multimodal masked autoencoder pretraining for downstream 3D bird’s-eye-view (BEV) object detection.

The framework is evaluated across three experimental settings:

- **nuScenes mini (all classes):** All ten detection classes.
- **nuScenes mini (pedestrian):** Pedestrian-only detection.
- **AGHRI:** Human detection using three fisheye cameras and LiDAR.

Semantic guidance is applied exclusively during pretraining. The resulting pretrained weights are used to train downstream LiDAR-only and camera–LiDAR detectors based on the [BEVFusion](https://github.com/mit-han-lab/bevfusion) framework. For AGHRI, downstream detection uses the [AGHRI-BEVFusion](https://github.com/Prabuddhi-05/AGHRI-BEVFusion) adaptation, which supports distortion-aware fisheye camera–LiDAR fusion.

The approach and initial nuScenes mini results are presented in [*Semantics-Guided Multimodal Masked Autoencoder Pretraining for 3D BEV Object Detection*](https://arxiv.org/abs/2605.25262), accepted as a lightning talk and poster at the ICRA 2026 Workshop on Semantics for Reliable Robot Autonomy.

**[Paper](https://arxiv.org/abs/2605.25262) | [Experiment Guide](docs/semantic_experiments/README.md) | [Model Checkpoints](https://zenodo.org/records/25769464)**

## Semantic Pretraining Methods

All methods retain a LiDAR voxel masking ratio of 70% and an image masking ratio of 75%. Semantic masking modifies the selection of occupied LiDAR voxels without changing the masking ratio, while semantic supervision introduces an auxiliary point-level semantic prediction loss alongside reconstruction.

| Method | Configuration | Pretraining Strategy |
| --- | --- | --- |
| Original UniM²AE | `original` | Uniform random LiDAR voxel masking and reconstruction. |
| Semantic Masking | `semantic_masking` | Semantic group-weighted voxel masking, assigning lower masking weights to important classes while maintaining the same number of masked voxels. |
| Decoder Semantic Supervision | `decoder_semantic` | Random masking with a point-level semantic head after the LiDAR reconstruction decoder. |
| Post-MMIM Semantic Supervision | `post_mmim_semantic` | Random masking with a point-level semantic head after MMIM and before the reconstruction decoder. |
| Combined Method | `semantic_masking_decoder_combined` | Semantic masking combined with decoder-side point-level semantic supervision. |

The auxiliary semantic heads are used only during pretraining and do not introduce additional downstream detection heads.

The [experiment guide](docs/semantic_experiments/README.md) provides the exact semantic weights and training stages for each method.

## Datasets and Results

The following table summarises the downstream camera–LiDAR detection results obtained with the combined semantic masking and semantic supervision method.

| Dataset | Detection Target | Pretraining Epochs | mAP (%) | NDS (%) | Evaluation Split | Details |
| --- | --- | ---: | ---: | ---: | --- | --- |
| nuScenes mini (all classes) | Ten classes | 200 | **26.46** | **32.39** | Validation | [Guide](docs/semantic_experiments/nuscenes_all/README.md) |
| nuScenes mini (pedestrian) | Pedestrian | 200 | **10.80** | — | Validation | [Guide](docs/semantic_experiments/nuscenes_ped/README.md) |
| AGHRI | Human | 50 | **98.27** | — | Held-out test | [Guide](docs/semantic_experiments/aghri/README.md) |

### Evaluation Notes

- The reported results correspond to different datasets and evaluation protocols and are not directly comparable.
- The nuScenes mini pedestrian-only setting retains all 323 training scans and 81 validation scans.
- The nuScenes mini pedestrian-only mAP is computed across the four pedestrian centre-distance thresholds, rather than across all ten nuScenes detection classes.
- AGHRI mAP is computed for the single `human` detection class using the AGHRI-specific evaluation protocol. AGHRI does not have an official NDS or nuScenes detection attributes.
- Both nuScenes mini settings are evaluated on the validation split, while AGHRI is evaluated on the held-out test split.
- The combined-method results on the nuScenes mini all-class setting, along with the nuScenes mini pedestrian-only and AGHRI experiments, are additional results not reported in the workshop paper.

Refer to the dataset-specific guides for full experimental comparisons and result provenance.

## Semantic Masking Visualisation

The figure below illustrates the input point cloud, occupied voxel priority groups, sampled voxel mask and point cloud reconstruction.

<p align="center">
  <img src="Pretrain/viz/nuscenes_all/semantic_masking/historical_mini_validation/figures/representative_sample_35_2x2.png"
       alt="nuScenes mini all-class semantic voxel masking example"
       width="760">
</p>

<p align="center">
  <em>Figure 1. Semantic-guided LiDAR voxel masking and reconstruction on nuScenes mini (all classes).</em>
</p>

The semantic priority and masking panels represent voxel centres, while the input and reconstruction panels represent individual points.

Additional visualisations:

- [nuScenes Mini – Pedestrian-Only Setting](Pretrain/viz/nuscenes_ped/semantic_masking/validation/figures/priority_masking_scene-0103_fa65a298.png)
- [AGHRI – Human Detection](Pretrain/viz/aghri/semantic_masking/test/figures/priority_masking_aghri-scene-0064_630922f2.png)
- [Visualisation Commands](docs/semantic_experiments/README.md#masking-figures)

## Datasets and Model Checkpoints

### Dataset Resources

| Resource | Description |
| --- | --- |
| [nuScenes](https://www.nuscenes.org/nuscenes) and [nuScenes Devkit](https://github.com/nutonomy/nuscenes-devkit) | Source data and evaluation conventions for both nuScenes mini settings. LiDARSeg annotations provide point-level semantic labels. |
| [AGHRI Dataset](https://doi.org/10.24385/lincoln.32982638) and [AGHRI Paper](https://doi.org/10.1016/j.compag.2026.112705) | Original camera images, LiDAR point clouds, calibration information and human annotations. |
| [AGHRI-nuScenes-tools](https://github.com/Prabuddhi-05/AGHRI-nuScenes-tools) | Dataset conversion and PKL generation tools for preparing the nuScenes-style AGHRI representation used in this repository. |
| [AGHRI SAM 2 Point Pseudo-Labels](https://zenodo.org/records/25765867) | Training-split weak semantic labels generated for AGHRI semantic pretraining. |

Further details on the generation and use of AGHRI point-level pseudo-labels are provided in the [AGHRI experiment guide](docs/semantic_experiments/aghri/README.md#aghri-point-pseudo-labels).

### Model Checkpoints

The [selected model checkpoints](https://zenodo.org/records/25769464) are available on Zenodo for all three experimental settings, including:

- Pretrained masked autoencoder checkpoints.
- Downstream LiDAR-only detector checkpoints.
- Evaluated downstream camera–LiDAR fusion detector checkpoints.

The checkpoint archive contains selected weights for the **combined method only**. Checkpoints for the other semantic pretraining methods are not included in this release.

Dataset files, pseudo-label binaries and model checkpoints are distributed separately and are not stored directly in this Git repository.

## Training and Evaluation

### Experiment Configurations

The pretraining configuration files are organised according to the three experimental settings:

| Experimental Setting | Configuration Directory |
| --- | --- |
| nuScenes mini (all classes) | [`Pretrain/configs/nuscenes_all/`](Pretrain/configs/nuscenes_all/) |
| nuScenes mini (pedestrian) | [`Pretrain/configs/nuscenes_ped/`](Pretrain/configs/nuscenes_ped/) |
| AGHRI | [`Pretrain/configs/aghri/`](Pretrain/configs/aghri/) |

Each directory contains a self-contained configuration file for each pretraining method.

### Training Pipeline

The training pipeline follows the UniM²AE pretraining and BEVFusion fine-tuning workflow. All three experimental settings use the same five-stage pipeline, with dataset-specific configurations and evaluation metrics.

| Stage | Description |
| --- | --- |
| 1. Masked Autoencoder Pretraining | Pretrain the multimodal masked autoencoder using the selected semantic pretraining method. |
| 2. Checkpoint Conversion | Convert the pretrained weights into formats compatible with the downstream BEVFusion detectors. |
| 3. LiDAR-Only Detector Training | Initialise the LiDAR-only detector using the pretrained LiDAR weights and fine-tune it on the downstream detection task. |
| 4. Camera–LiDAR Fusion Detector Training | Initialise the fusion detector using the selected LiDAR detector checkpoint together with the pretrained camera and MMIM weights, and fine-tune the multimodal detector. |
| 5. Evaluation | Select the best fusion checkpoint using the dataset-specific validation metric and evaluate it on the complete validation split. |

The overall workflow is illustrated below:

```text
Multimodal Masked Autoencoder Pretraining
                    |
          Checkpoint Conversion
                    |
          LiDAR-Only Fine-Tuning
                    |
        Best LiDAR Checkpoint
                    +
     Pretrained Camera and MMIM Weights
                    |
       Camera–LiDAR Fusion Fine-Tuning
                    |
        Best Fusion Checkpoint
                    |
              Evaluation
```

Checkpoint selection is performed using the corresponding validation metric:

- **nuScenes mini (all classes):** Standard ten-class nuScenes mAP.
- **nuScenes mini (pedestrian):** Pedestrian-only mAP.
- **AGHRI:** AGHRI human detection mAP.

The default training pipeline concludes with full validation. The reported held-out AGHRI test results are obtained through a separate test evaluation of the selected fusion checkpoint.

### Running Experiments

Experiments can be executed either directly using the training and evaluation tools or through the automated Slurm launchers.

#### Direct Execution

The [Direct Commands Guide](docs/semantic_experiments/DIRECT_COMMANDS.md) provides complete commands for all five training stages across the three experimental settings, including checkpoint conversion, checkpoint selection and evaluation.

For example, to train the nuScenes mini all-class LiDAR-only detector from an existing converted pretraining checkpoint, run the following commands from the repository root with four GPUs allocated and the fine-tuning environment active:

```bash
cd Finetune/bevfusion

torchpack dist-run -v -np 4 python tools/train.py \
  configs/nuscenes/det/transfusion/secfpn/lidar/sstv2.yaml \
  --run-dir runs/semantic_nuscenes_all_semantic_masking_example1_e200_lidar \
  --load_from pretrained/semantic_nuscenes_all_semantic_masking_example1_e200/unim2ae-lidar-only-pre.pth \
  --checkpoint_config.max_keep_ckpts 20
```

The converted pretraining checkpoint must be available before executing this command. All direct commands require compatible software environments, dataset files and GPU resources.

#### Slurm Execution

To execute the complete five-stage pipeline automatically, submit a Slurm dependency chain from the cluster repository root:

```bash
bash slurm/submit_semantic_chain.sh nuscenes_all semantic_masking batch1
```

The launcher accepts three arguments:

```bash
bash slurm/submit_semantic_chain.sh <dataset> <method> <run_tag>
```

| Argument | Supported Values |
| --- | --- |
| `dataset` | `nuscenes_all`, `nuscenes_ped`, `aghri` |
| `method` | `original`, `semantic_masking`, `decoder_semantic`, `post_mmim_semantic`, `semantic_masking_decoder_combined` |
| `run_tag` | User-defined identifier for the experiment. |

Each stage is submitted with a dependency on the successful completion of the preceding stage.

The Slurm launchers assume the project's installed environments and container. Use a new run tag for each experiment to avoid conflicts with existing output directories.

### Running Individual Stages

Individual stages can also be submitted using [`slurm/semantic_stage.sh`](slurm/semantic_stage.sh), provided that the required prerequisite stages have been completed.

For example, to submit only the LiDAR detector training stage:

```bash
sbatch --export=ALL,SEMANTIC_RUN_TAG=batch1 \
  slurm/semantic_stage.sh nuscenes_all semantic_masking lidar
```

Further details are available in the [Experiment Guide](docs/semantic_experiments/README.md) and [Direct Commands Guide](docs/semantic_experiments/DIRECT_COMMANDS.md).

## Acknowledgements

This repository builds upon the [UniM²AE ECCV 2024 implementation](https://github.com/hollow-503/UniM2AE) and its BEVFusion fine-tuning workflow.

## Citation

If you use this repository or its associated resources in your research, please cite the relevant publications and resources:

- [Semantics-Guided Multimodal Masked Autoencoder Pretraining for 3D BEV Object Detection](https://arxiv.org/abs/2605.25262)
- [Original UniM²AE Paper](https://doi.org/10.1007/978-3-031-72670-5_17)

For experiments involving AGHRI, please also cite:

- [AGHRI Dataset](https://doi.org/10.24385/lincoln.32982638)
- [AGHRI Paper](https://doi.org/10.1016/j.compag.2026.112705)

If using the released pseudo-labels or model checkpoints, please cite the corresponding Zenodo records:

- [AGHRI SAM 2 Point Pseudo-Labels](https://zenodo.org/records/25765867)
- [Selected Combined-Method Checkpoints](https://zenodo.org/records/25769464)
