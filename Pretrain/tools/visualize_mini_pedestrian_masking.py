"""Draw four-panel nuScenes mini pedestrian-priority masking figures.

Run from Pretrain/. Validation labels select examples and supply the same
keyframe semantic evidence used by training. The saved pretraining model
produces the actual voxel mask and masked-point reconstruction.
"""

import argparse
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
from mmdet3d.datasets.pipelines.loading import LoadLidarSegLabels
from mmdet3d.models import build_model
from visualize_aghri_semantic_masking import (
    MaskCapture, batch_zero_points, reconstruction_points_for_single_scan)
from visualize_semantic_masking import make_labelled_test_config


PEDESTRIAN_IDS = (2, 3, 4, 6)


def select_validation_scans(dataset, data_root, count):
    """Choose pedestrian scans across scenes, then fill to the requested count."""
    version_dir = data_root / 'v1.0-mini'
    scenes = {row['token']: row['name'] for row in
              json.loads((version_dir / 'scene.json').read_text())}
    sample_scenes = {row['token']: scenes[row['scene_token']] for row in
                     json.loads((version_dir / 'sample.json').read_text())}
    label_paths = LoadLidarSegLabels(
        data_root=str(data_root), version='v1.0-mini'
    )._build_sample_token_to_lidarseg_path()
    candidates = []
    for index, info in enumerate(dataset.data_infos):
        token = info['token']
        if token not in label_paths or token not in sample_scenes:
            raise ValueError('Missing validation label or scene for {}'.format(token))
        labels = np.fromfile(label_paths[token], dtype=np.uint8)
        pedestrian_points = int(np.isin(labels, PEDESTRIAN_IDS).sum())
        if pedestrian_points:
            candidates.append(dict(index=index, token=token,
                                   scene=sample_scenes[token],
                                   pedestrian_points=pedestrian_points))
    candidates.sort(key=lambda row: (-row['pedestrian_points'], row['index']))
    by_scene = {}
    for row in candidates:
        by_scene.setdefault(row['scene'], []).append(row)
    selected = []
    while len(selected) < count and any(by_scene.values()):
        for scene in sorted(by_scene):
            if by_scene[scene]:
                selected.append(by_scene[scene].pop(0))
                if len(selected) == count:
                    break
    if not selected:
        raise ValueError('No pedestrian-labelled scans in validation split')
    return selected


def save_figure(result, snapshot, model, row, output_dir, seed, checkpoint):
    coors = snapshot['coors']
    if np.any(coors[:, 0] != 0):
        raise ValueError('Expected one validation scan per batch')
    human = snapshot['human']
    masked = snapshot['masked']
    if not (len(coors) == len(human) == len(masked)):
        raise ValueError('Captured voxel groups and mask have different lengths')

    pc_range = np.asarray(model.voxel_encoder.point_cloud_range, dtype=float)
    voxel_size = np.asarray([model.voxel_encoder.vx,
                             model.voxel_encoder.vy,
                             model.voxel_encoder.vz], dtype=float)
    xy = coors[:, [3, 2]] * voxel_size[:2] + pc_range[:2] + voxel_size[:2] / 2
    source = batch_zero_points(result['gt_points'], result['gt_points_batch'])
    reconstructed, predicted_count, visible_count = reconstruction_points_for_single_scan(
        result, source, coors, masked, pc_range, voxel_size)

    fig, axes = plt.subplots(2, 2, figsize=(14, 14), constrained_layout=True)
    ax_input, ax_groups, ax_mask, ax_reconstruction = axes.flat
    if len(source):
        ax_input.scatter(source[:, 0], source[:, 1], c=source[:, 2],
                         s=0.6, cmap='viridis', rasterized=True)
    ax_input.set_title('(a) Input LiDAR point cloud (BEV)')

    ax_groups.scatter(xy[~human, 0], xy[~human, 1], s=4,
                      c='#b8b8b8', rasterized=True,
                      label='Other / background (n={})'.format(int((~human).sum())))
    ax_groups.scatter(xy[human, 0], xy[human, 1], s=13,
                      c='#e41a1c', rasterized=True,
                      label='Pedestrian priority (n={})'.format(int(human.sum())))
    ax_groups.set_title('(b) Pedestrian and other occupied voxel groups')
    ax_groups.legend(loc='upper right', fontsize=9)

    ax_mask.scatter(xy[~masked, 0], xy[~masked, 1], s=5,
                    c='#2ca25f', rasterized=True,
                    label='Unmasked (n={})'.format(int((~masked).sum())))
    ax_mask.scatter(xy[masked, 0], xy[masked, 1], s=5,
                    c='#de2d26', rasterized=True,
                    label='Masked (n={})'.format(int(masked.sum())))
    ax_mask.set_title('(c) Semantic-guided LiDAR voxel masking')
    ax_mask.legend(loc='upper right', fontsize=9)

    if len(reconstructed):
        ax_reconstruction.scatter(reconstructed[:, 0], reconstructed[:, 1],
                                  c=reconstructed[:, 2], s=0.6,
                                  cmap='viridis', rasterized=True)
    ax_reconstruction.set_title(
        '(d) Predicted masked + original visible LiDAR points (BEV)')
    for ax in axes.flat:
        ax.set(xlim=(pc_range[0], pc_range[3]),
               ylim=(pc_range[1], pc_range[4]),
               xlabel='LiDAR x (m)', ylabel='LiDAR y (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=0.25, linewidth=0.5)
    fig.suptitle('{} | validation index {} | pedestrian/other mask weights 0.10/1.20'.format(
        row['scene'], row['index']), fontsize=15)
    output_path = output_dir / 'priority_masking_{}_{}.png'.format(
        row['scene'], row['token'][:8])
    fig.savefig(str(output_path), dpi=180)
    plt.close(fig)

    summary = dict(
        scene=row['scene'], validation_index=row['index'], token=row['token'],
        keyframe_pedestrian_points=row['pedestrian_points'], seed=seed,
        input_points=int(len(source)), reconstructed_points=int(len(reconstructed)),
        predicted_masked_points=int(predicted_count),
        visible_original_points=int(visible_count),
        occupied_voxels=int(len(masked)), masked_voxels=int(masked.sum()),
        masked_ratio=float(masked.mean()),
        pedestrian_voxels=int(human.sum()),
        pedestrian_masked_voxels=int(np.count_nonzero(human & masked)),
        other_voxels=int((~human).sum()),
        other_masked_voxels=int(np.count_nonzero((~human) & masked)),
        checkpoint=str(checkpoint))
    output_path.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Saved {}: mask {:.2%}, pedestrian voxels {}'.format(
        output_path, summary['masked_ratio'], summary['pedestrian_voxels']),
        flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/nuscenes_ped/nuscenes_ped_semantic_masking.py')
    parser.add_argument('--checkpoint', default='work_dirs/mini_ped_all_semantic_masking_200e/epoch_200.pth')
    parser.add_argument('--output-dir', default='viz/nuscenes_ped/semantic_masking/validation/figures')
    parser.add_argument('--num-samples', type=int, default=6)
    parser.add_argument('--seed', type=int, default=35)
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error('--num-samples must be positive')
    checkpoint = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not checkpoint.is_file():
        parser.error('Checkpoint not found: {}'.format(checkpoint))
    set_random_seed(args.seed, deterministic=True)
    cfg = Config.fromfile(args.config)
    middle = cfg.model.middle_encoder
    if not (middle.semantic_masking and middle.priority_masking and
            middle.high_priority_weight == 0.10 and
            middle.background_weight == 1.20 and
            middle.target_total_mask_ratio == 0.7 and
            sorted(middle.high_priority_ids) == list(PEDESTRIAN_IDS)):
        parser.error('Config does not match pedestrian-priority masking')
    dataset = build_dataset(make_labelled_test_config(cfg))
    data_root = Path(cfg.data.test.data_root).resolve()
    selected = select_validation_scans(dataset, data_root, args.num_samples)
    print('Selected {} pedestrian-containing validation scans'.format(len(selected)),
          flush=True)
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
    print('Checkpoint loaded; starting visualization', flush=True)
    model.eval()
    capture = MaskCapture(model.middle_encoder)
    wrapped = MMDataParallel(model, device_ids=[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'run_info.json').write_text(json.dumps(dict(
        config=str(Path(args.config).resolve()), checkpoint=str(checkpoint),
        validation_pkl=str(Path(cfg.data.test.ann_file).resolve()),
        data_root=str(data_root), seed=args.seed, selected=selected,
        note='Keyframe LiDARSeg pedestrian IDs 2/3/4/6 define priority. '
             'Unlabelled sweep points remain in the scene and fall in the other group. '
             'Figures are qualitative pretraining visualizations, not detection evaluation.'
    ), indent=2) + '\n')
    try:
        for row, data in zip(selected, loader):
            capture.snapshot = None
            for key in ('point_sem_labels', 'point_sem_valid_mask'):
                if isinstance(data[key], list):
                    if len(data[key]) != 1:
                        raise ValueError('Expected one test augmentation')
                    data[key] = data[key][0]
            camera_dir = output_dir / 'camera' / row['token'][:8]
            camera_dir.parent.mkdir(exist_ok=True)
            print('Visualizing {} ({})'.format(row['scene'], row['token']), flush=True)
            with torch.no_grad():
                result = wrapped(return_loss=False, rescale=True, pretrain=True,
                                 out_dir=str(camera_dir), **data)
            if capture.snapshot is None:
                raise RuntimeError('No priority mask captured for {}'.format(row['token']))
            save_figure(result, capture.snapshot, model, row, output_dir,
                        args.seed, checkpoint)
            plt.close('all')
    finally:
        capture.close()


if __name__ == '__main__':
    main()
