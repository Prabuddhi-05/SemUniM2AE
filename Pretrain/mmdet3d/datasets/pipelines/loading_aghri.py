"""Load AGHRI fisheye images and point-aligned weak human labels."""

import os
from pathlib import Path

import numpy as np
from PIL import Image
from mmdet.datasets.builder import PIPELINES


@PIPELINES.register_module()
class LoadAGHRIFisheyeImages:
    def __call__(self, results):
        paths = results['image_paths']
        if len(paths) != 3:
            raise ValueError('Expected front, left, and right AGHRI fisheye images')
        images = []
        for path in paths:
            with Image.open(path) as source:
                images.append(source.convert('RGB').copy())
        if len({image.size for image in images}) != 1:
            raise ValueError('AGHRI fisheye images must have equal native sizes')
        results['filename'] = paths
        results['img'] = images
        results['img_shape'] = images[0].size
        results['ori_shape'] = images[0].size
        results['pad_shape'] = images[0].size
        results['scale_factor'] = 1.0
        return results


@PIPELINES.register_module()
class LoadAGHRIPseudoLabels:
    """Load one SAM 2 pseudo-label per raw AGHRI keyframe LiDAR point.

    Must run after ``LoadPointsFromFile`` and before any point filtering or
    shuffling so the saved point order can be checked exactly. The later point
    transforms carry labels and validity through the same indexing operations.
    """

    def __init__(self, label_dir):
        self.label_dir = Path(label_dir)
        self._trace_count = 0

    def __call__(self, results):
        token = str(results['sample_idx'])
        trace = os.environ.get('AGHRI_PRETRAIN_TRACE') == '1' and self._trace_count < 2
        if trace:
            print('[aghri-pretrain-trace] worker=%s labels:start token=%s' %
                  (os.getpid(), token), flush=True)
        label_file = self.label_dir / (token + '.npz')
        if not label_file.is_file():
            raise FileNotFoundError('Missing AGHRI pseudo-labels: %s' % label_file)
        with np.load(label_file, allow_pickle=False) as data:
            labels = np.asarray(data['labels'], dtype=np.int64)
            saved_token = str(data['token'])
            saved_count = int(data['point_count'])
            support_views = np.asarray(data['support_views'])

        point_count = len(results['points'])
        if saved_token != token or saved_count != point_count or len(labels) != point_count:
            raise ValueError(
                'AGHRI pseudo-label token/count mismatch for %s: saved token=%s, '
                'saved count=%d, points=%d, labels=%d' %
                (token, saved_token, saved_count, point_count, len(labels)))
        if not np.isin(labels, (-1, 0, 1)).all():
            raise ValueError('Invalid AGHRI pseudo-label class for %s' % token)
        if len(support_views) != point_count or np.any((labels == 1) & (support_views < 1)):
            raise ValueError('AGHRI human label without camera support for %s' % token)

        results['point_sem_labels'] = labels
        # The masking code places every non-human voxel in the other group;
        # keeping -1 invalid also preserves it for later point-wise losses.
        results['point_sem_valid_mask'] = labels != -1
        if trace:
            self._trace_count += 1
            print('[aghri-pretrain-trace] worker=%s labels:done token=%s points=%d' %
                  (os.getpid(), token, point_count), flush=True)
        return results
