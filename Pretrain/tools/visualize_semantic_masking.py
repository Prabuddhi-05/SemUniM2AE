"""Visualize a priority mask applied with pretraining model weights.

Run from Pretrain/ with the semantic_masking config. This script changes only
the in-memory validation pipeline so that keyframe lidarseg labels are loaded.
It does not change training code or checkpoints.
"""

import argparse
import copy
import json
from pathlib import Path
from torch.utils.data import Subset

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model
from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model


def make_labelled_test_config(cfg):
    """Use deterministic test transforms, adding the training label loader."""
    dataset_cfg = copy.deepcopy(cfg.data.test)
    pipeline = dataset_cfg.pipeline
    label_loaders = [step for step in cfg.train_pipeline
                     if step['type'] == 'LoadLidarSegLabels']
    if len(label_loaders) != 1:
        raise ValueError('Expected one LoadLidarSegLabels step in train_pipeline')
    sweep_positions = [i for i, step in enumerate(pipeline)
                       if step['type'] == 'LoadPointsFromMultiSweeps']
    if len(sweep_positions) != 1:
        raise ValueError('Expected one LoadPointsFromMultiSweeps step in test pipeline')
    pipeline.insert(sweep_positions[0] + 1, copy.deepcopy(label_loaders[0]))
    aug = next(step for step in pipeline if step['type'] == 'MultiScaleFlipAug3D')
    collect = next(step for step in aug['transforms'] if step['type'] == 'Collect3D')
    for key in ('point_sem_labels', 'point_sem_valid_mask'):
        if key not in collect['keys']:
            collect['keys'].append(key)
    dataset_cfg.test_mode = True
    return dataset_cfg


class MaskCapture:
    """Observe one forward pass without changing the masking implementation."""

    def __init__(self, middle_encoder):
        self.middle_encoder = middle_encoder
        self.original = middle_encoder.mask_voxels
        self.pre_hook = middle_encoder.register_forward_pre_hook(self.before_forward)
        self.snapshot = None
        middle_encoder.mask_voxels = self.mask_voxels

    def before_forward(self, _module, inputs):
        # Inputs: voxel features, voxel coordinates, point features, point coordinates.
        self.low_level_points = inputs[2]

    def mask_voxels(self, *args, **kwargs):
        decoder_info, encoder_info = self.original(*args, **kwargs)
        voxel_coors = args[1]
        point_coors = kwargs['point_coors']
        labels = kwargs['point_sem_labels']
        valid = kwargs['point_sem_valid_mask']
        if labels is None or valid is None:
            raise ValueError('Visualization requires aligned lidarseg labels and valid mask')
        groups = self.middle_encoder._build_priority_voxel_groups(
            voxel_coors, point_coors, labels, valid)
        group_ids = torch.zeros(len(voxel_coors), device=voxel_coors.device,
                                dtype=torch.long)
        group_ids[groups['low_voxel_mask']] = 1
        group_ids[groups['medium_voxel_mask']] = 2
        group_ids[groups['high_voxel_mask']] = 3

        point_ids = self.middle_encoder.get_voxel_indices(point_coors)
        voxel_ids = self.middle_encoder.get_voxel_indices(voxel_coors)
        valid = valid.bool().reshape(-1)
        counts = torch.bincount(point_ids[valid],
                                minlength=int(voxel_ids.max().item()) + 1)
        keyframe_voxels = counts[voxel_ids] > 0
        keyframe_points = self.low_level_points[valid & (point_coors[:, 0] == 0), :3]
        self.snapshot = dict(
            voxel_coors=voxel_coors.detach().cpu().numpy(),
            group_ids=group_ids.detach().cpu().numpy(),
            mask=decoder_info['mask'].detach().cpu().numpy().astype(bool),
            keyframe_voxels=keyframe_voxels.detach().cpu().numpy().astype(bool),
            keyframe_points=keyframe_points.detach().cpu().numpy(),
        )
        return decoder_info, encoder_info

    def close(self):
        self.middle_encoder.mask_voxels = self.original
        self.pre_hook.remove()


def reconstructed_keyframe_points(result, snapshot, point_cloud_range, voxel_size):
    points = result.get('points')
    batches = result.get('points_batch')
    if points is None or batches is None:
        return np.empty((0, 3), dtype=np.float32)
    points = points.detach().cpu().numpy()[batches.detach().cpu().numpy() == 0]
    coors = snapshot['voxel_coors']
    keyframe = snapshot['keyframe_voxels'] & (coors[:, 0] == 0)
    if not np.any(keyframe):
        return np.empty((0, 3), dtype=np.float32)
    voxel_keys = set(map(tuple, coors[keyframe, 1:4].tolist()))
    grid = np.floor((points[:, :3] - np.asarray(point_cloud_range[:3])) /
                    np.asarray(voxel_size)).astype(np.int64)
    keep = np.fromiter(((z, y, x) in voxel_keys for x, y, z in grid),
                       dtype=bool, count=len(points))
    return points[keep]


def save_figure(result, snapshot, model, output_path, sample_index):
    coors = snapshot['voxel_coors']
    visible = snapshot['keyframe_voxels'] & (coors[:, 0] == 0)
    coors = coors[visible]
    groups = snapshot['group_ids'][visible]
    mask = snapshot['mask'][visible]
    cloud_range = [float(x) for x in model.voxel_encoder.point_cloud_range]
    voxel_size = [float(model.voxel_encoder.vx), float(model.voxel_encoder.vy),
                  float(model.voxel_encoder.vz)]
    xy = (coors[:, [3, 2]] * np.asarray(voxel_size[:2])
          + np.asarray(cloud_range[:2]) + np.asarray(voxel_size[:2]) / 2)
    input_points = snapshot['keyframe_points']
    reconstructed = reconstructed_keyframe_points(result, snapshot, cloud_range, voxel_size)

    fig, axes = plt.subplots(1, 4, figsize=(24, 6), constrained_layout=True)
    for ax, points, title in ((axes[0], input_points, 'Keyframe LiDAR'),
                              (axes[3], reconstructed, 'Reconstructed points')):
        if len(points):
            ax.scatter(points[:, 0], points[:, 1], s=0.4, c=points[:, 2],
                       cmap='viridis', rasterized=True)
        ax.set_title(title)
    for group_id, name, color in ((0, 'Background', '#b8b8b8'),
                                  (1, 'Low', '#4daf4a'),
                                  (2, 'Medium', '#377eb8'),
                                  (3, 'High', '#e41a1c')):
        selected = groups == group_id
        axes[1].scatter(xy[selected, 0], xy[selected, 1], s=2, c=color,
                        label='{} ({})'.format(name, int(selected.sum())))
    axes[1].set_title('Semantic priority groups')
    axes[1].legend(markerscale=4, fontsize=8)
    for state, name, color in ((False, 'Unmasked', '#2ca25f'),
                               (True, 'Masked', '#de2d26')):
        selected = mask == state
        axes[2].scatter(xy[selected, 0], xy[selected, 1], s=2, c=color,
                        label='{} ({})'.format(name, int(selected.sum())))
    axes[2].set_title('Priority mask')
    axes[2].legend(markerscale=4, fontsize=8)
    for ax in axes:
        ax.set(xlim=(cloud_range[0], cloud_range[3]),
               ylim=(cloud_range[1], cloud_range[4]), xlabel='x (m)', ylabel='y (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=0.3, linewidth=0.3)
    fig.savefig(str(output_path), dpi=180)
    plt.close(fig)

    all_groups = snapshot['group_ids']
    all_mask = snapshot['mask']
    summary = dict(sample_index=sample_index, total_voxels=int(len(all_mask)),
                   masked_voxels=int(all_mask.sum()),
                   masked_ratio=float(all_mask.mean()),
                   displayed_keyframe_voxels=int(visible.sum()),
                   groups={})
    for group_id, name in enumerate(('background', 'low', 'medium', 'high')):
        selected = all_groups == group_id
        summary['groups'][name] = dict(total=int(selected.sum()),
                                       masked=int(np.count_nonzero(all_mask & selected)))
    with output_path.with_suffix('.json').open('w') as handle:
        json.dump(summary, handle, indent=2)
    print('Saved {} (global LiDAR mask {:.2%})'.format(output_path, summary['masked_ratio']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/nuscenes_all/nuscenes_all_semantic_masking.py')
    parser.add_argument('--checkpoint', default='work_dirs/original/epoch_200.pth')
    parser.add_argument('--output-dir', default='viz/priority_mask_on_original')
    parser.add_argument('--start-index', type=int, default=0)
    parser.add_argument('--num-samples', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.num_samples < 1 or args.start_index < 0:
        parser.error('--num-samples must be positive and --start-index nonnegative')
    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        parser.error('Checkpoint not found: {}'.format(checkpoint_path))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'run_info.json').open('w') as handle:
        json.dump(dict(checkpoint=str(checkpoint_path),
                       masking_config=str(Path(args.config).resolve()),
                       seed=args.seed,
                       note='Priority masking is applied at visualization time; '
                            'the checkpoint may have been trained with random masking.'),
                  handle, indent=2)
    set_random_seed(args.seed, deterministic=True)

    cfg = Config.fromfile(args.config)
    middle_cfg = cfg.model.middle_encoder
    if not (middle_cfg.get('semantic_masking') and middle_cfg.get('priority_masking')):
        parser.error('Config must enable semantic_masking and priority_masking')
    dataset = build_dataset(make_labelled_test_config(cfg))
    stop = min(len(dataset), args.start_index + args.num_samples)
    if args.start_index >= stop:
        parser.error('Start index is outside the dataset')
    subset = Subset(dataset, range(args.start_index, stop))
    subset.CLASSES = dataset.CLASSES
    loader = build_dataloader(subset, samples_per_gpu=1, workers_per_gpu=0,
                              dist=False, shuffle=False)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16') is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, str(checkpoint_path), map_location='cpu')
    model.eval()
    capture = MaskCapture(model.middle_encoder)
    wrapped_model = MMDataParallel(model, device_ids=[0])
    try:
        for sample_index, data in zip(range(args.start_index, stop), loader):
            capture.snapshot = None
            # MultiScaleFlipAug3D wraps labels in an augmentation list. The
            # pretraining forward path expects one tensor/list per sample.
            for key in ('point_sem_labels', 'point_sem_valid_mask'):
                if isinstance(data[key], list):
                    if len(data[key]) != 1:
                        raise ValueError('Expected exactly one test augmentation')
                    data[key] = data[key][0]
            camera_path = output_dir / 'camera_{}'.format(sample_index)
            with torch.no_grad():
                result = wrapped_model(return_loss=False, rescale=True, pretrain=True,
                                       out_dir=str(camera_path), **data)
            if capture.snapshot is None:
                raise RuntimeError('No priority mask was captured for sample {}'.format(sample_index))
            save_figure(result, capture.snapshot, model,
                        output_dir / 'priority_masking_{}.png'.format(sample_index),
                        sample_index)
            plt.close('all')
    finally:
        capture.close()


if __name__ == '__main__':
    main()
