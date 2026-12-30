"""AGHRI PKL adapter for reconstruction pretraining (no detection evaluation)."""

import os

import numpy as np
from mmdet.datasets import DATASETS

from .nuscenes_dataset import NuScenesDataset


@DATASETS.register_module()
class AGHRIPretrainDataset(NuScenesDataset):
    CLASSES = ('human',)

    def __init__(self, *args, expected_camera_order=(
            'cam_fish_front', 'cam_fish_left', 'cam_fish_right'), **kwargs):
        self.expected_camera_order = tuple(expected_camera_order)
        super().__init__(*args, **kwargs)
        if self.version != 'v1.0-aghri':
            raise ValueError('Expected v1.0-aghri PKLs, got %r' % self.version)

    def get_data_info(self, index):
        info = self.data_infos[index]
        if tuple(info['cams']) != self.expected_camera_order:
            raise ValueError('AGHRI camera order differs from config at sample %d' % index)
        if info.get('sweeps'):
            raise ValueError('AGHRI original baseline uses keyframe LiDAR only')
        data = super().get_data_info(index)
        data['pts_filename'] = os.path.join(self.data_root, data['pts_filename'])
        data['image_paths'] = [os.path.join(self.data_root, path)
                               for path in data['image_paths']]
        data['aghri_fisheye'] = True
        data['camera_distortion_coefficients'] = []
        for camera in info['cams'].values():
            if camera.get('distortion_model') != 'equidistant':
                raise ValueError('Fisheye pretraining expects equidistant calibration')
            coeffs = np.asarray(camera['distortion_coefficients'], dtype=np.float64)
            if coeffs.shape != (4,):
                raise ValueError('Expected four fisheye distortion coefficients')
            data['camera_distortion_coefficients'].append(coeffs)
        return data
