"""Draw four-panel AGHRI test visualizations from the masking-only checkpoint.

The point labels are generated separately with SAM 2 for selected test scans.
Masking and reconstruction come from one real UniM2AE inference pass; no
ground-truth detection boxes are loaded by this script.
"""

import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model
from mmdet.apis import set_random_seed
from torch.utils.data import Subset

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model


class MaskCapture:
    """Record the real occupied voxels and the mask selected by the model."""

    def __init__(self, middle_encoder):
        self.middle_encoder = middle_encoder
        self.original = middle_encoder.mask_voxels
        self.snapshot = None
        middle_encoder.mask_voxels = self.capture

    def capture(self, *args, **kwargs):
        decoder_info, encoder_info = self.original(*args, **kwargs)
        real_coors = args[1]
        groups = self.middle_encoder._build_priority_voxel_groups(
            real_coors, kwargs['point_coors'], kwargs['point_sem_labels'],
            kwargs['point_sem_valid_mask'])
        real_count = len(real_coors)
        real_mask = decoder_info['mask'][:real_count]
        if len(real_mask) != real_count:
            raise ValueError('Mask length differs from occupied voxel count')
        self.snapshot = dict(
            coors=real_coors.detach().cpu().numpy(),
            human=groups['high_voxel_mask'].detach().cpu().numpy().astype(bool),
            masked=real_mask.detach().cpu().numpy().astype(bool),
        )
        return decoder_info, encoder_info

    def close(self):
        self.middle_encoder.mask_voxels = self.original


def labelled_test_config(cfg, ann_file, data_root, label_dir):
    dataset_cfg = copy.deepcopy(cfg.data.val)
    dataset_cfg.ann_file = str(ann_file)
    dataset_cfg.data_root = str(data_root)
    dataset_cfg.test_mode = True
    pipeline = dataset_cfg.pipeline
    point_positions = [i for i, step in enumerate(pipeline)
                       if step['type'] == 'LoadPointsFromFile']
    if len(point_positions) != 1:
        raise ValueError('Expected one LoadPointsFromFile step')
    pipeline.insert(point_positions[0] + 1, dict(
        type='LoadAGHRIPseudoLabels', label_dir=str(label_dir)))
    collect = [step for step in pipeline if step['type'] == 'Collect3D']
    if len(collect) != 1:
        raise ValueError('Expected one Collect3D step')
    collect[0]['keys'] += ['point_sem_labels', 'point_sem_valid_mask']
    return dataset_cfg


def select_labelled_scans(dataset, label_dir, num_samples):
    selected = []
    seen_scenes = set()
    available_tokens = {path.stem for path in label_dir.glob('*.npz')}
    for index, info in enumerate(dataset.data_infos):
        token = info['token']
        if token not in available_tokens:
            continue
        path = label_dir / (token + '.npz')
        with np.load(path, allow_pickle=False) as data:
            labels = data['labels']
            saved_token = str(data['token'])
            human_points = int(np.count_nonzero(labels == 1))
        if saved_token != token or human_points == 0:
            continue
        scene = info['scene_name']
        if scene in seen_scenes:
            continue
        selected.append(dict(index=index, token=token, scene=scene,
                             human_points=human_points))
        seen_scenes.add(scene)
        if len(selected) == num_samples:
            break
    if not selected:
        raise ValueError('No labelled AGHRI test scans with human points found')
    return selected


def batch_zero_points(points, batch_ids):
    if points is None:
        return np.empty((0, 3), dtype=np.float32)
    xyz = points.detach().cpu().numpy()
    if batch_ids is not None:
        batch_ids = batch_ids.detach().cpu().numpy()
        if len(batch_ids) != len(xyz):
            raise ValueError('Point and batch-ID counts differ: {} vs {}'.format(
                len(xyz), len(batch_ids)))
        xyz = xyz[batch_ids == 0]
    return xyz[:, :3]


def reconstruction_points_for_single_scan(result, source, coors, masked,
                                          point_cloud_range, voxel_size):
    """Join predicted masked points with original points in visible voxels.

    UniM2AE's test_pretrain appends padded visible GT voxels to predicted
    points, but points_batch covers only the predictions. Use its first
    len(points_batch) rows for masked predictions and the original, unpadded
    input points for visible voxels. The visualizer has one scan per batch.
    """
    points = result['points']
    if points is None:
        return np.empty((0, 3), dtype=np.float32), 0, 0
    batch_ids = result.get('points_batch')
    if batch_ids is None:
        raise ValueError('Missing masked-prediction batch IDs')
    ids = batch_ids.detach().cpu().numpy()
    if len(ids) > len(points) or np.any(ids != 0):
        raise ValueError('Reconstruction is not from one test scan')
    predicted_masked = points[:len(ids)].detach().cpu().numpy()[:, :3]

    grid_size = np.rint((point_cloud_range[3:] - point_cloud_range[:3]) /
                        voxel_size).astype(np.int64)
    point_indices = np.floor((source[:, :3] - point_cloud_range[:3]) /
                             voxel_size).astype(np.int64)
    in_grid = np.all((point_indices >= 0) & (point_indices < grid_size), axis=1)
    x_size, y_size = grid_size[:2]
    point_keys = ((point_indices[:, 2] * y_size + point_indices[:, 1]) *
                  x_size + point_indices[:, 0])
    visible_coors = coors[~masked]
    visible_keys = ((visible_coors[:, 1] * y_size + visible_coors[:, 2]) *
                    x_size + visible_coors[:, 3])
    visible_original = source[in_grid & np.isin(point_keys, visible_keys)]
    combined = np.concatenate([predicted_masked, visible_original], axis=0)
    return combined, len(predicted_masked), len(visible_original)


def save_figure(result, snapshot, model, selected, output_dir, seed, checkpoint):
    coors = snapshot['coors']
    if np.any(coors[:, 0] != 0):
        raise ValueError('Expected one AGHRI scan per visualization batch')
    real = coors[:, 0] == 0
    coors = coors[real]
    human = snapshot['human'][real]
    masked = snapshot['masked'][real]
    pc_range = np.asarray([float(x) for x in
                           model.voxel_encoder.point_cloud_range], dtype=float)
    voxel_size = np.array([float(model.voxel_encoder.vx),
                           float(model.voxel_encoder.vy),
                           float(model.voxel_encoder.vz)])
    xy = coors[:, [3, 2]] * voxel_size[:2] + pc_range[:2] + voxel_size[:2] / 2
    source = batch_zero_points(result['gt_points'], result['gt_points_batch'])
    reconstructed, predicted_count, visible_count = reconstruction_points_for_single_scan(
        result, source, coors, masked, pc_range, voxel_size)

    fig, axes = plt.subplots(2, 2, figsize=(14, 14), constrained_layout=True)
    ax_input, ax_groups, ax_mask, ax_reconstruction = axes.flat
    if len(source):
        ax_input.scatter(source[:, 0], source[:, 1], c=source[:, 2],
                         s=1.0, cmap='viridis', rasterized=True)
    ax_input.set_title('(a) Input LiDAR point cloud (BEV)')

    ax_groups.scatter(xy[~human, 0], xy[~human, 1], s=5,
                      c='#b8b8b8', label='Other / background (n={})'.format(
                          int((~human).sum())), rasterized=True)
    ax_groups.scatter(xy[human, 0], xy[human, 1], s=14,
                      c='#e41a1c', label='Human priority (n={})'.format(
                          int(human.sum())), rasterized=True)
    ax_groups.set_title('(b) Human and other voxel groups')
    ax_groups.legend(loc='upper right', fontsize=9)

    ax_mask.scatter(xy[~masked, 0], xy[~masked, 1], s=6,
                    c='#2ca25f', label='Unmasked (n={})'.format(
                        int((~masked).sum())), rasterized=True)
    ax_mask.scatter(xy[masked, 0], xy[masked, 1], s=6,
                    c='#de2d26', label='Masked (n={})'.format(
                        int(masked.sum())), rasterized=True)
    ax_mask.set_title('(c) Semantic-guided LiDAR voxel masking')
    ax_mask.legend(loc='upper right', fontsize=9)

    if len(reconstructed):
        ax_reconstruction.scatter(reconstructed[:, 0], reconstructed[:, 1],
                                  c=reconstructed[:, 2], s=1.0,
                                  cmap='viridis', rasterized=True)
    ax_reconstruction.set_title('(d) Predicted masked + original visible LiDAR points (BEV)')

    for ax in axes.flat:
        ax.set(xlim=(pc_range[0], pc_range[3]),
               ylim=(pc_range[1], pc_range[4]),
               xlabel='LiDAR x (m)', ylabel='LiDAR y (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=0.25, linewidth=0.5)
    fig.suptitle('{} | test index {} | human/other mask weights 0.10/1.20'.format(
        selected['scene'], selected['index']), fontsize=15)
    filename = 'priority_masking_{}_{}.png'.format(
        selected['scene'], selected['token'][:8])
    path = output_dir / filename
    fig.savefig(str(path), dpi=180)
    plt.close(fig)

    summary = dict(
        scene=selected['scene'], test_index=selected['index'],
        token=selected['token'], seed=seed,
        input_points=int(len(source)), reconstructed_points=int(len(reconstructed)),
        predicted_masked_points=int(predicted_count),
        visible_original_points=int(visible_count),
        occupied_voxels=int(len(masked)), masked_voxels=int(masked.sum()),
        masked_ratio=float(masked.mean()),
        human_voxels=int(human.sum()),
        human_masked_voxels=int(np.count_nonzero(human & masked)),
        other_voxels=int((~human).sum()),
        other_masked_voxels=int(np.count_nonzero((~human) & masked)),
        pseudo_human_points=selected['human_points'],
        checkpoint=str(checkpoint),
    )
    path.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Saved {}: mask {:.2%}, human voxels {}'.format(
        path, summary['masked_ratio'], summary['human_voxels']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/aghri/aghri_semantic_masking.py')
    parser.add_argument('--checkpoint', default='work_dirs/aghri_semantic_masking_h010_b120_50e/epoch_50.pth')
    parser.add_argument('--ann-file', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--label-dir', required=True)
    parser.add_argument('--output-dir', default='viz/aghri/semantic_masking/test/figures')
    parser.add_argument('--num-samples', type=int, default=6)
    parser.add_argument('--seed', type=int, default=35)
    args = parser.parse_args()
    if args.num_samples <= 0:
        parser.error('--num-samples must be positive')
    checkpoint = Path(args.checkpoint).resolve()
    ann_file = Path(args.ann_file).resolve()
    label_dir = Path(args.label_dir).resolve()
    data_root = Path(args.data_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not checkpoint.is_file() or not ann_file.is_file() or not label_dir.is_dir():
        parser.error('Checkpoint, test PKL, or test labels are missing')
    output_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed, deterministic=True)
    cfg = Config.fromfile(args.config)
    middle = cfg.model.middle_encoder
    if not (middle.semantic_masking and middle.priority_masking and
            middle.high_priority_weight == 0.10 and
            middle.background_weight == 1.20 and
            middle.target_total_mask_ratio == 0.7):
        parser.error('Config does not match the AGHRI 0.10/1.20 priority mask')
    dataset = build_dataset(labelled_test_config(cfg, ann_file, data_root, label_dir))
    selected = select_labelled_scans(dataset, label_dir, args.num_samples)
    print('Selected {} labelled AGHRI test scans'.format(len(selected)), flush=True)
    subset = Subset(dataset, [row['index'] for row in selected])
    subset.CLASSES = dataset.CLASSES
    loader = build_dataloader(subset, samples_per_gpu=1, workers_per_gpu=0,
                              dist=False, shuffle=False)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16') is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, str(checkpoint), map_location='cpu')
    print('Checkpoint loaded; starting inference', flush=True)
    model.eval()
    capture = MaskCapture(model.middle_encoder)
    wrapped = MMDataParallel(model, device_ids=[0])
    (output_dir / 'run_info.json').write_text(json.dumps(dict(
        checkpoint=str(checkpoint), config=str(Path(args.config).resolve()),
        ann_file=str(ann_file), data_root=str(data_root),
        pseudo_labels=str(label_dir), seed=args.seed,
        note='Test pseudo-labels and test 3D boxes are used only to visualize '
             'pretraining masking; this is not the downstream detector evaluation.'
    ), indent=2) + '\n')
    try:
        for row, data in zip(selected, loader):
            print('Visualizing {} ({})'.format(row['scene'], row['token']), flush=True)
            capture.snapshot = None
            camera_dir = output_dir / 'camera'
            camera_dir.mkdir(exist_ok=True)
            # UniM2AE.forward(pretrain=True) expects the same outer
            # augmentation list produced by MultiScaleFlipAug3D. The AGHRI
            # test pipeline is deterministic and has no such wrapper, so add
            # its single augmentation here. Keep point labels as a per-sample
            # batch: extract_feat consumes those directly after points[0].
            for key in ('points', 'img', 'img_metas'):
                if isinstance(data[key], list):
                    raise TypeError('Expected an unaugmented AGHRI %s batch' % key)
                data[key] = [data[key]]
            for key in ('point_sem_labels', 'point_sem_valid_mask'):
                if isinstance(data[key], list):
                    if len(data[key]) != 1:
                        raise ValueError('Expected one AGHRI test augmentation')
                    data[key] = data[key][0]
            with torch.no_grad():
                result = wrapped(return_loss=False, rescale=True, pretrain=True,
                                 out_dir=str(camera_dir / row['token'][:8]), **data)
            if capture.snapshot is None:
                raise RuntimeError('No priority mask captured for {}'.format(row['token']))
            save_figure(result, capture.snapshot, model, row, output_dir,
                        args.seed, checkpoint)
            plt.close('all')
    finally:
        capture.close()


if __name__ == '__main__':
    main()
