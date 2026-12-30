import json
import os

import mmcv
import numpy as np

from mmdet3d.core.points import BasePoints, get_points_type
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import LoadAnnotations
from PIL import Image


@PIPELINES.register_module()
class LoadMultiViewImageFromFiles(object):
    """Load multi channel images from a list of separate channel files.

    Expects results['img_filename'] to be a list of filenames.

    Args:
        to_float32 (bool): Whether to convert the img to float32.
            Defaults to False.
        color_type (str): Color type of the file. Defaults to 'unchanged'.
    """

    def __init__(self, to_float32=False, color_type='unchanged'):
        self.to_float32 = to_float32
        self.color_type = color_type

    def __call__(self, results):
        """Call function to load multi-view image from files."""
        filename = results['image_paths']
        images = []
        for name in filename:
            images.append(Image.open(name))

        results["filename"] = filename
        results["img"] = images
        results["img_shape"] = images[0].size
        results["ori_shape"] = images[0].size
        results["pad_shape"] = images[0].size
        results["scale_factor"] = 1.0
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(to_float32={self.to_float32}, '
        repr_str += f"color_type='{self.color_type}')"
        return repr_str


@PIPELINES.register_module()
class LoadPointsFromMultiSweeps(object):
    """Load points from multiple sweeps.

    This is usually used for nuScenes dataset to utilize previous sweeps.

    In this modified version, we also build:
        - results['point_sem_valid_mask']
        - results['keyframe_point_keep_mask']

    Semantics convention:
        True  -> point belongs to the current keyframe and can carry a lidarseg label
        False -> point comes from an extra sweep / padded sweep and should be ignored
                 by the semantic branch
    """

    def __init__(self,
                 sweeps_num=10,
                 load_dim=5,
                 use_dim=[0, 1, 2, 4],
                 file_client_args=dict(backend='disk'),
                 pad_empty_sweeps=False,
                 remove_close=False,
                 close_radius=1.0,
                 test_mode=False,
                 kitti=False):
        self.load_dim = load_dim
        self.sweeps_num = sweeps_num
        self.use_dim = use_dim
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.pad_empty_sweeps = pad_empty_sweeps
        self.remove_close = remove_close
        self.test_mode = test_mode
        self.close_radius = close_radius
        self.kitti = kitti

    def _load_points(self, pts_filename):
        """Private function to load point clouds data."""
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)
        try:
            pts_bytes = self.file_client.get(pts_filename)
            points = np.frombuffer(pts_bytes, dtype=np.float32)
        except ConnectionError:
            mmcv.check_file_exist(pts_filename)
            if pts_filename.endswith('.npy'):
                points = np.load(pts_filename)
            else:
                points = np.fromfile(pts_filename, dtype=np.float32)
        return points

    def _remove_close(self, points, radius=1.0):
        """Removes points too close within a certain radius from origin."""
        if isinstance(points, np.ndarray):
            points_numpy = points
        elif isinstance(points, BasePoints):
            points_numpy = points.tensor.numpy()
        else:
            raise NotImplementedError
        x_filt = np.abs(points_numpy[:, 0]) < radius
        y_filt = np.abs(points_numpy[:, 1]) < radius
        not_close = np.logical_not(np.logical_and(x_filt, y_filt))
        return points[not_close]

    def _get_not_close_mask(self, points, radius=1.0):
        """Return boolean keep-mask for points outside the close radius."""
        if isinstance(points, np.ndarray):
            points_numpy = points
        elif isinstance(points, BasePoints):
            points_numpy = points.tensor.numpy()
        else:
            raise NotImplementedError
        x_filt = np.abs(points_numpy[:, 0]) < radius
        y_filt = np.abs(points_numpy[:, 1]) < radius
        not_close = np.logical_not(np.logical_and(x_filt, y_filt))
        return not_close

    def _num_points(self, points):
        if isinstance(points, np.ndarray):
            return points.shape[0]
        elif isinstance(points, BasePoints):
            return points.tensor.shape[0]
        else:
            raise NotImplementedError

    def __call__(self, results):
        """Call function to load multi-sweep point clouds from files."""
        point_sem_valid_mask_list = []

        if self.kitti:
            points = results['points']
            points[:, 3] = 0
            sweep_points_list = [points]
            ts = 0
            n_sweeps = 0

            keyframe_keep_mask = np.ones(self._num_points(points), dtype=np.bool_)
            keyframe_points = points
            point_sem_valid_mask_list.append(
                np.ones(self._num_points(keyframe_points), dtype=np.bool_)
            )
            results['keyframe_point_keep_mask'] = keyframe_keep_mask
        else:
            points = results['points']
            points.tensor[:, 4] = 0

            if self.remove_close:
                keyframe_keep_mask = self._get_not_close_mask(points, self.close_radius)
                keyframe_points = points[keyframe_keep_mask]
            else:
                keyframe_keep_mask = np.ones(self._num_points(points), dtype=np.bool_)
                keyframe_points = points

            sweep_points_list = [keyframe_points]
            point_sem_valid_mask_list.append(
                np.ones(self._num_points(keyframe_points), dtype=np.bool_)
            )
            results['keyframe_point_keep_mask'] = keyframe_keep_mask

            ts = results['timestamp']
            n_sweeps = len(results['sweeps'])

        if self.pad_empty_sweeps and n_sweeps == 0:
            for _ in range(self.sweeps_num):
                repeated_points = keyframe_points
                sweep_points_list.append(repeated_points)
                point_sem_valid_mask_list.append(
                    np.zeros(self._num_points(repeated_points), dtype=np.bool_)
                )
        else:
            if n_sweeps <= self.sweeps_num:
                choices = np.arange(n_sweeps)
            elif self.test_mode:
                choices = np.arange(self.sweeps_num)
            else:
                choices = np.random.choice(n_sweeps, self.sweeps_num, replace=False)

            for idx in choices:
                sweep = results['sweeps'][idx]
                points_sweep = self._load_points(sweep['data_path'])
                points_sweep = np.copy(points_sweep).reshape(-1, self.load_dim)
                if self.remove_close:
                    points_sweep = self._remove_close(points_sweep, self.close_radius)
                sweep_ts = sweep['timestamp'] / 1e6
                points_sweep[:, :3] = points_sweep[:, :3] @ sweep[
                    'sensor2lidar_rotation'].T
                points_sweep[:, :3] += sweep['sensor2lidar_translation']
                points_sweep[:, 4] = ts - sweep_ts
                points_sweep = points.new_point(points_sweep)
                sweep_points_list.append(points_sweep)

                point_sem_valid_mask_list.append(
                    np.zeros(self._num_points(points_sweep), dtype=np.bool_)
                )

        points = points.cat(sweep_points_list)
        if not self.kitti:
            points = points[:, self.use_dim]

        results['points'] = points
        results['point_sem_valid_mask'] = np.concatenate(
            point_sem_valid_mask_list, axis=0
        ).astype(np.bool_)

        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(sweeps_num={self.sweeps_num})'


@PIPELINES.register_module()
class LoadPointsFromFile(object):
    """Load Points From File."""

    def __init__(self,
                 coord_type,
                 load_dim=6,
                 use_dim=[0, 1, 2],
                 shift_height=False,
                 use_color=False,
                 file_client_args=dict(backend='disk'),
                 kitti=False):
        self.shift_height = shift_height
        self.use_color = use_color
        if isinstance(use_dim, int):
            use_dim = list(range(use_dim))
        assert max(use_dim) < load_dim, \
            f'Expect all used dimensions < {load_dim}, got {use_dim}'
        assert coord_type in ['CAMERA', 'LIDAR', 'DEPTH']

        self.coord_type = coord_type
        self.load_dim = load_dim
        self.use_dim = use_dim
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.kitti = kitti

    def _load_points(self, pts_filename):
        """Private function to load point clouds data."""
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)
        try:
            pts_bytes = self.file_client.get(pts_filename)
            points = np.frombuffer(pts_bytes, dtype=np.float32)
        except ConnectionError:
            mmcv.check_file_exist(pts_filename)
            if pts_filename.endswith('.npy'):
                points = np.load(pts_filename)
            else:
                points = np.fromfile(pts_filename, dtype=np.float32)
        return points

    def __call__(self, results):
        """Call function to load points data from file."""
        pts_filename = results['pts_filename']
        points = self._load_points(pts_filename)
        points = points.reshape(-1, self.load_dim)
        points = points[:, self.use_dim]
        if self.kitti:
            points = np.concatenate([points[:, :3], np.zeros((len(points), 1))], 1)
        attribute_dims = None

        if self.shift_height:
            floor_height = np.percentile(points[:, 2], 0.99)
            height = points[:, 2] - floor_height
            points = np.concatenate(
                [points[:, :3],
                 np.expand_dims(height, 1), points[:, 3:]], 1)
            attribute_dims = dict(height=3)

        if self.use_color:
            assert len(self.use_dim) >= 6
            if attribute_dims is None:
                attribute_dims = dict()
            attribute_dims.update(
                dict(color=[
                    points.shape[1] - 3,
                    points.shape[1] - 2,
                    points.shape[1] - 1,
                ]))

        points_class = get_points_type(self.coord_type)
        points = points_class(
            points, points_dim=points.shape[-1], attribute_dims=attribute_dims)
        results['points'] = points
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__ + '('
        repr_str += f'shift_height={self.shift_height}, '
        repr_str += f'use_color={self.use_color}, '
        repr_str += f'file_client_args={self.file_client_args}, '
        repr_str += f'load_dim={self.load_dim}, '
        repr_str += f'use_dim={self.use_dim})'
        return repr_str


@PIPELINES.register_module()
class LoadLidarSegLabels(object):
    """Load raw nuScenes lidarseg labels for the current keyframe and align them
    with the merged point cloud (keyframe + sweeps).

    Output fields:
        results['point_sem_labels']     : int64 array, length = number of merged points
        results['point_sem_valid_mask'] : bool array, same length

    Convention:
        - keyframe points with real labels keep raw lidarseg IDs [0..31]
        - sweep-only / padded-sweep points are assigned ignore label -1
    """

    def __init__(self,
                 data_root,
                 version='v1.0-mini',
                 ignore_label=-1,
                 label_mapping=None,
                 file_client_args=dict(backend='disk')):
        self.data_root = os.path.abspath(data_root)
        self.version = version
        self.ignore_label = int(ignore_label)
        if label_mapping not in (None, 'pedestrian_binary'):
            raise ValueError(f'Unsupported lidarseg label mapping: {label_mapping}')
        self.label_mapping = label_mapping

        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.sample_token_to_lidarseg_path = None

    def _build_sample_token_to_lidarseg_path(self):
        version_dir = os.path.join(self.data_root, self.version)

        sample_data_json = os.path.join(version_dir, 'sample_data.json')
        lidarseg_json = os.path.join(version_dir, 'lidarseg.json')

        mmcv.check_file_exist(sample_data_json)
        mmcv.check_file_exist(lidarseg_json)

        with open(sample_data_json, 'r') as f:
            sample_data = json.load(f)

        with open(lidarseg_json, 'r') as f:
            lidarseg = json.load(f)

        sample_token_to_sd_token = {}
        for rec in sample_data:
            filename = rec.get('filename', '')
            if rec.get('is_key_frame', False) and filename.startswith('samples/LIDAR_TOP/'):
                sample_token_to_sd_token[rec['sample_token']] = rec['token']

        sd_token_to_label_relpath = {}
        for rec in lidarseg:
            sd_token = rec.get('sample_data_token', rec.get('token'))
            if sd_token is None:
                continue
            sd_token_to_label_relpath[sd_token] = rec['filename']

        sample_token_to_lidarseg_path = {}
        for sample_token, sd_token in sample_token_to_sd_token.items():
            if sd_token in sd_token_to_label_relpath:
                relpath = sd_token_to_label_relpath[sd_token]
                sample_token_to_lidarseg_path[sample_token] = os.path.join(
                    self.data_root, relpath
                )

        if len(sample_token_to_lidarseg_path) == 0:
            raise RuntimeError(
                'Failed to build sample_token -> lidarseg path mapping. '
                f'Please check the dataset structure under: {self.data_root}'
            )

        return sample_token_to_lidarseg_path

    def _load_labels(self, label_filename):
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)
        try:
            label_bytes = self.file_client.get(label_filename)
            labels = np.frombuffer(label_bytes, dtype=np.uint8).copy()
        except ConnectionError:
            mmcv.check_file_exist(label_filename)
            labels = np.fromfile(label_filename, dtype=np.uint8)
        return labels

    def _num_points(self, points):
        if isinstance(points, BasePoints):
            return points.tensor.shape[0]
        elif isinstance(points, np.ndarray):
            return points.shape[0]
        else:
            raise NotImplementedError

    def __call__(self, results):
        if self.sample_token_to_lidarseg_path is None:
            self.sample_token_to_lidarseg_path = self._build_sample_token_to_lidarseg_path()

        # ========================= CHANGED FOR TOKEN / SAMPLE_IDX FALLBACK =========================
        if 'token' in results:
            sample_token = results['token']
        elif 'sample_idx' in results:
            sample_token = results['sample_idx']
        else:
            raise KeyError("LoadLidarSegLabels expects results['token'] or results['sample_idx'].")
        # ==========================================================================================

        if sample_token not in self.sample_token_to_lidarseg_path:
            raise KeyError(
                f'No lidarseg file found for sample token: {sample_token}'
            )

        label_filename = self.sample_token_to_lidarseg_path[sample_token]
        keyframe_labels = self._load_labels(label_filename).astype(np.int64)

        # Apply the same keyframe remove_close filtering as the keyframe points.
        if 'keyframe_point_keep_mask' in results:
            keyframe_keep_mask = results['keyframe_point_keep_mask']
            if len(keyframe_keep_mask) != len(keyframe_labels):
                raise ValueError(
                    "Mismatch between keyframe_point_keep_mask and raw keyframe labels: "
                    f"{len(keyframe_keep_mask)} vs {len(keyframe_labels)}"
                )
            keyframe_labels = keyframe_labels[keyframe_keep_mask]

        point_sem_valid_mask = results.get('point_sem_valid_mask', None)

        if point_sem_valid_mask is None:
            point_sem_valid_mask = np.ones(len(keyframe_labels), dtype=np.bool_)
            point_sem_labels = keyframe_labels
        else:
            point_sem_valid_mask = np.asarray(point_sem_valid_mask).astype(np.bool_)
            point_sem_labels = np.full(
                point_sem_valid_mask.shape[0],
                fill_value=self.ignore_label,
                dtype=np.int64
            )

            n_valid_points = int(point_sem_valid_mask.sum())
            if n_valid_points != len(keyframe_labels):
                raise ValueError(
                    "Mismatch between valid keyframe points and filtered lidarseg labels: "
                    f"{n_valid_points} valid points vs {len(keyframe_labels)} labels"
                )

            point_sem_labels[point_sem_valid_mask] = keyframe_labels

        n_total_points = self._num_points(results['points'])
        if len(point_sem_labels) != n_total_points:
            raise ValueError(
                "point_sem_labels length does not match number of merged points: "
                f"{len(point_sem_labels)} vs {n_total_points}"
            )

        if self.label_mapping == 'pedestrian_binary':
            # Raw nuScenes lidarseg: 2, 3, 4, 6 are pedestrian variants;
            # 0 is noise. Sweep points have no lidarseg annotation.
            valid = point_sem_valid_mask & (point_sem_labels > 0)
            if np.any(point_sem_labels[valid] > 31):
                raise ValueError('Unexpected raw nuScenes lidarseg class ID')
            binary_labels = np.full(point_sem_labels.shape, self.ignore_label,
                                    dtype=np.int64)
            binary_labels[valid] = np.isin(
                point_sem_labels[valid], [2, 3, 4, 6]).astype(np.int64)
            point_sem_labels = binary_labels
            point_sem_valid_mask = valid

        results['point_sem_labels'] = point_sem_labels
        results['point_sem_valid_mask'] = point_sem_valid_mask
        return results

    def __repr__(self):
        return (f"{self.__class__.__name__}("
                f"data_root='{self.data_root}', "
                f"version='{self.version}', "
                f"ignore_label={self.ignore_label})")


@PIPELINES.register_module()
class LoadAnnotations3D(LoadAnnotations):
    """Load Annotations3D."""

    def __init__(self,
                 with_bbox_3d=True,
                 with_label_3d=True,
                 with_attr_label=False,
                 with_mask_3d=False,
                 with_seg_3d=False,
                 with_bbox=False,
                 with_label=False,
                 with_mask=False,
                 with_seg=False,
                 with_bbox_depth=False,
                 poly2mask=True,
                 seg_3d_dtype='int',
                 file_client_args=dict(backend='disk')):
        super().__init__(
            with_bbox,
            with_label,
            with_mask,
            with_seg,
            poly2mask,
            file_client_args=file_client_args)
        self.with_bbox_3d = with_bbox_3d
        self.with_bbox_depth = with_bbox_depth
        self.with_label_3d = with_label_3d
        self.with_attr_label = with_attr_label
        self.with_mask_3d = with_mask_3d
        self.with_seg_3d = with_seg_3d
        self.seg_3d_dtype = seg_3d_dtype

    def _load_bboxes_3d(self, results):
        results['gt_bboxes_3d'] = results['ann_info']['gt_bboxes_3d']
        results['bbox3d_fields'].append('gt_bboxes_3d')
        return results

    def _get_lidar_depth(self, lidar_points, img, lidar2image, lidar2camera):
        pts_img, depth = self._map_pointcloud_to_image(
            lidar_points=lidar_points,
            img=img,
            lidar2image=lidar2image.copy(),
            lidar2camera=lidar2camera)
        return np.concatenate([pts_img[:2, :].T, depth[:, None]],
                              axis=1).astype(np.float32)

    def _map_pointcloud_to_image(
        self,
        lidar_points,
        img,
        lidar2image,
        lidar2camera,
        min_dist: float = 0.0,
    ):
        nbr_points = lidar_points.coord.shape[0]
        lidar_points_pad = np.concatenate(
            (np.array(lidar_points.coord),
             np.ones((nbr_points, 1), dtype=np.float32)),
            axis=1)

        lidar2camera_ = lidar2camera @ lidar_points_pad.T
        depths = lidar2camera_[2, :]
        coloring = depths

        points = lidar2image @ lidar_points_pad.T
        points = points[:3, :]
        points = points / points[2:3, :].repeat(3, 0).reshape(3, nbr_points)

        mask = np.ones(depths.shape[0], dtype=bool)
        mask = np.logical_and(mask, depths > min_dist)
        mask = np.logical_and(mask, points[0, :] > 1)
        mask = np.logical_and(mask, points[0, :] < img.size[0] - 1)
        mask = np.logical_and(mask, points[1, :] > 1)
        mask = np.logical_and(mask, points[1, :] < img.size[1] - 1)
        points = points[:, mask]
        coloring = coloring[mask]

        return points, coloring

    def _load_bboxes_depth(self, results):
        if "center2d" in results["ann_info"]:
            results['centers2d'] = results['ann_info']['centers2d']
        if "depths" in results["ann_info"]:
            results['depths'] = results['ann_info']['depths']
        else:
            results["depths"] = []
            for img, lidar2image, lidar2camera in zip(results["img"],
                                                      results["lidar2image"],
                                                      results["lidar2camera"]):
                results["depths"].append(
                    self._get_lidar_depth(results["points"],
                                          img,
                                          lidar2image,
                                          lidar2camera))
        return results

    def _load_labels_3d(self, results):
        results['gt_labels_3d'] = results['ann_info']['gt_labels_3d']
        return results

    def _load_attr_labels(self, results):
        results['attr_labels'] = results['ann_info']['attr_labels']
        return results

    def _load_masks_3d(self, results):
        pts_instance_mask_path = results['ann_info']['pts_instance_mask_path']

        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)
        try:
            mask_bytes = self.file_client.get(pts_instance_mask_path)
            pts_instance_mask = np.frombuffer(mask_bytes, dtype=np.int_)
        except ConnectionError:
            mmcv.check_file_exist(pts_instance_mask_path)
            pts_instance_mask = np.fromfile(
                pts_instance_mask_path, dtype=np.int64)

        results['pts_instance_mask'] = pts_instance_mask
        results['pts_mask_fields'].append('pts_instance_mask')
        return results

    def _load_semantic_seg_3d(self, results):
        pts_semantic_mask_path = results['ann_info']['pts_semantic_mask_path']

        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)
        try:
            mask_bytes = self.file_client.get(pts_semantic_mask_path)
            pts_semantic_mask = np.frombuffer(
                mask_bytes, dtype=self.seg_3d_dtype).copy()
        except ConnectionError:
            mmcv.check_file_exist(pts_semantic_mask_path)
            pts_semantic_mask = np.fromfile(
                pts_semantic_mask_path, dtype=np.int64)

        results['pts_semantic_mask'] = pts_semantic_mask
        results['pts_seg_fields'].append('pts_semantic_mask')
        return results

    def __call__(self, results):
        results = super().__call__(results)
        if self.with_bbox_3d:
            results = self._load_bboxes_3d(results)
            if results is None:
                return None
        if self.with_bbox_depth:
            results = self._load_bboxes_depth(results)
            if results is None:
                return None
        if self.with_label_3d:
            results = self._load_labels_3d(results)
        if self.with_attr_label:
            results = self._load_attr_labels(results)
        if self.with_mask_3d:
            results = self._load_masks_3d(results)
        if self.with_seg_3d:
            results = self._load_semantic_seg_3d(results)

        return results

    def __repr__(self):
        indent_str = '    '
        repr_str = self.__class__.__name__ + '(\n'
        repr_str += f'{indent_str}with_bbox_3d={self.with_bbox_3d}, '
        repr_str += f'{indent_str}with_label_3d={self.with_label_3d}, '
        repr_str += f'{indent_str}with_attr_label={self.with_attr_label}, '
        repr_str += f'{indent_str}with_mask_3d={self.with_mask_3d}, '
        repr_str += f'{indent_str}with_seg_3d={self.with_seg_3d}, '
        repr_str += f'{indent_str}with_bbox={self.with_bbox}, '
        repr_str += f'{indent_str}with_label={self.with_label}, '
        repr_str += f'{indent_str}with_mask={self.with_mask}, '
        repr_str += f'{indent_str}with_seg={self.with_seg}, '
        repr_str += f'{indent_str}with_bbox_depth={self.with_bbox_depth}, '
        repr_str += f'{indent_str}poly2mask={self.poly2mask})'
        return repr_str
