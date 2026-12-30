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
        """Call function to load multi-view image from files.

        Args:
            results (dict): Result dict containing multi-view image filenames.

        Returns:
            dict: The result dict containing the multi-view image data. \
                Added keys and values are described below.

                - filename (str): Multi-view image filenames.
                - img (np.ndarray): Multi-view image arrays.
                - img_shape (tuple[int]): Shape of multi-view image arrays.
                - ori_shape (tuple[int]): Shape of original image arrays.
                - pad_shape (tuple[int]): Shape of padded image arrays.
                - scale_factor (float): Scale factor.
                - img_norm_cfg (dict): Normalization configuration of images.
        """
        filename = results['image_paths']
        # img is of shape (h, w, c, num_views)
        images = []
        for name in filename:
            images.append(Image.open(name))
        
        results["filename"] = filename
        # unravel to list, see `DefaultFormatBundle` in formating.py
        # which will transpose each image separately and then stack into array
        results["img"] = images
        # [1600, 900]
        results["img_shape"] = images[0].size
        results["ori_shape"] = images[0].size
        # Set initial values for default meta_keys
        results["pad_shape"] = images[0].size
        results["scale_factor"] = 1.0
        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(to_float32={self.to_float32}, '
        repr_str += f"color_type='{self.color_type}')"
        return repr_str


@PIPELINES.register_module()
class LoadPointsFromMultiSweeps(object):
    """Load points from multiple sweeps.

    This is usually used for nuScenes dataset to utilize previous sweeps.

    Args:
        sweeps_num (int): Number of sweeps. Defaults to 10.
        load_dim (int): Dimension number of the loaded points. Defaults to 5.
        use_dim (list[int]): Which dimension to use. Defaults to [0, 1, 2, 4].
        file_client_args (dict): Config dict of file clients, refer to
            https://github.com/open-mmlab/mmcv/blob/master/mmcv/fileio/file_client.py
            for more details. Defaults to dict(backend='disk').
        pad_empty_sweeps (bool): Whether to repeat keyframe when
            sweeps is empty. Defaults to False.
        remove_close (bool): Whether to remove close points.
            Defaults to False.
        test_mode (bool): If test_model=True used for testing, it will not
            randomly sample sweeps but select the nearest N frames.
            Defaults to False.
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
        """Private function to load point clouds data.

        Args:
            pts_filename (str): Filename of point clouds data.

        Returns:
            np.ndarray: An array containing point clouds data.
        """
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
        """Removes point too close within a certain radius from origin.

        Args:
            points (np.ndarray | :obj:`BasePoints`): Sweep points.
            radius (float): Radius below which points are removed.
                Defaults to 1.0.

        Returns:
            np.ndarray: Points after removing.
        """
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

    def __call__(self, results):
        """Call function to load multi-sweep point clouds from files.

        Args:
            results (dict): Result dict containing multi-sweep point cloud \
                filenames.

        Returns:
            dict: The result dict containing the multi-sweep points data. \
                Added key and value are described below.

                - points (np.ndarray | :obj:`BasePoints`): Multi-sweep point \
                    cloud arrays.
        """
        if self.kitti:
            points = results['points']
            points[:,3] = 0
            sweep_points_list = [points]
            ts = 0
            n_sweeps = 0
        else:
            points = results['points']
            points.tensor[:, 4] = 0
            sweep_points_list = [self._remove_close(points, self.close_radius) if self.remove_close else points]
            ts = results['timestamp']
            n_sweeps = len(results['sweeps'])
        if self.pad_empty_sweeps and n_sweeps == 0:
            for i in range(self.sweeps_num):
                if self.remove_close:
                    sweep_points_list.append(self._remove_close(points, self.close_radius))
                else:
                    sweep_points_list.append(points)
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

        points = points.cat(sweep_points_list)
        if self.kitti:
            points = points
        else:
            points = points[:, self.use_dim]
        results['points'] = points
        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        return f'{self.__class__.__name__}(sweeps_num={self.sweeps_num})'


@PIPELINES.register_module()
class LoadPointsFromFile(object):
    """Load Points From File.

    Load sunrgbd and scannet points from file.

    Args:
        coord_type (str): The type of coordinates of points cloud.
            Available options includes:
            - 'LIDAR': Points in LiDAR coordinates.
            - 'DEPTH': Points in depth coordinates, usually for indoor dataset.
            - 'CAMERA': Points in camera coordinates.
        load_dim (int): The dimension of the loaded points.
            Defaults to 6.
        use_dim (list[int]): Which dimensions of the points to be used.
            Defaults to [0, 1, 2]. For KITTI dataset, set use_dim=4
            or use_dim=[0, 1, 2, 3] to use the intensity dimension.
        shift_height (bool): Whether to use shifted height. Defaults to False.
        use_color (bool): Whether to use color features. Defaults to False.
        file_client_args (dict): Config dict of file clients, refer to
            https://github.com/open-mmlab/mmcv/blob/master/mmcv/fileio/file_client.py
            for more details. Defaults to dict(backend='disk').
    """

    def __init__(self,
                 coord_type,
                 load_dim=6,
                 use_dim=[0, 1, 2],
                 shift_height=False,
                 use_color=False,
                 file_client_args=dict(backend='disk'),
                 kitti=False
                 ):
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
        """Private function to load point clouds data.

        Args:
            pts_filename (str): Filename of point clouds data.

        Returns:
            np.ndarray: An array containing point clouds data.
        """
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
        """Call function to load points data from file.

        Args:
            results (dict): Result dict containing point clouds data.

        Returns:
            dict: The result dict containing the point clouds data. \
                Added key and value are described below.

                - points (:obj:`BasePoints`): Point clouds data.
        """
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
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__ + '('
        repr_str += f'shift_height={self.shift_height}, '
        repr_str += f'use_color={self.use_color}, '
        repr_str += f'file_client_args={self.file_client_args}, '
        repr_str += f'load_dim={self.load_dim}, '
        repr_str += f'use_dim={self.use_dim})'
        return repr_str


# ========================= CHANGED FOR SEMANTIC MASKING DEBUG =========================
@PIPELINES.register_module()
class LoadLidarSegLabels(object):
    """Load point-wise lidarseg labels for the current LiDAR KEYFRAME.

    IMPORTANT:
        This transform is intended for the first semantic-masking debug run,
        where ``number_of_sweeps = 0`` in the pretraining pipeline.

    Why:
        The official nuScenes lidarseg labels are aligned with the current
        LiDAR keyframe. If extra sweeps are merged later, those additional
        points will not have exact matching semantic labels unless a separate
        propagation / pseudo-labelling strategy is added.

    WHAT WAS CHANGED:
        1. REMOVED root inference from ``results['pts_filename']``.
           The previous version tried to discover the nuScenes root by walking
           upward from the point cloud path, which failed on the cluster.

        2. ADDED explicit ``data_root`` and ``version`` arguments.
           These are passed from the config, so the transform always knows
           exactly where to find:
               - sample_data.json
               - lidarseg.json
               - lidarseg label .bin files

        3. KEPT the rest of the logic the same:
           - build sample_token -> lidarseg label path mapping once
           - load one semantic label per keyframe LiDAR point
           - store labels in ``results['point_sem_labels']``

    Args:
        data_root (str):
            nuScenes dataset root, e.g. './data/nuscenes/'.
        version (str):
            nuScenes version folder, e.g. 'v1.0-mini'.
        file_client_args (dict):
            File client arguments.
    """

    def __init__(self,
                 data_root,
                 version='v1.0-mini',
                 file_client_args=dict(backend='disk')):
        # ---------------------------------------------------------------------
        # ADDED: use explicit dataset root and version from config.
        # This avoids fragile root inference from pts_filename.
        # ---------------------------------------------------------------------
        self.data_root = os.path.abspath(data_root)
        self.version = version

        self.file_client_args = file_client_args.copy()
        self.file_client = None

        # Cache built on first use:
        #   sample_token -> absolute lidarseg label file path
        self.sample_token_to_lidarseg_path = None

    def _build_sample_token_to_lidarseg_path(self):
        """Build and cache:
            sample_token -> absolute lidarseg label file path

        Uses:
            - sample_data.json to find the LIDAR_TOP keyframe sample_data token
              for each sample token.
            - lidarseg.json to map that sample_data token to its lidarseg file.
        """
        version_dir = os.path.join(self.data_root, self.version)

        sample_data_json = os.path.join(version_dir, 'sample_data.json')
        lidarseg_json = os.path.join(version_dir, 'lidarseg.json')

        mmcv.check_file_exist(sample_data_json)
        mmcv.check_file_exist(lidarseg_json)

        with open(sample_data_json, 'r') as f:
            sample_data = json.load(f)

        with open(lidarseg_json, 'r') as f:
            lidarseg = json.load(f)

        # sample_token -> LIDAR_TOP keyframe sample_data token
        # ========================= CHANGED FOR SEMANTIC MASKING DEBUG =========================
        # CHANGED:
        # sample_data.json records in this setup do not expose a direct "channel" field.
        # So identify the LiDAR keyframe using the file path instead:
        #   filename starts with "samples/LIDAR_TOP/"
        sample_token_to_sd_token = {}
        for rec in sample_data:
            filename = rec.get('filename', '')
            if rec.get('is_key_frame', False) and filename.startswith('samples/LIDAR_TOP/'):
                sample_token_to_sd_token[rec['sample_token']] = rec['token']
        # ======================================================================================

        # sample_data token -> lidarseg relative path
        # ========================= CHANGED FOR SEMANTIC MASKING DEBUG =========================
        # CHANGED:
        # Some lidarseg metadata files store the link to the LiDAR sample_data record as
        # 'sample_data_token' rather than using the lidarseg record's own 'token'.
        # We therefore read 'sample_data_token' first, and only fall back to 'token'
        # if needed.
        sd_token_to_label_relpath = {}
        for rec in lidarseg:
            sd_token = rec.get('sample_data_token', rec.get('token'))
            if sd_token is None:
                continue
            sd_token_to_label_relpath[sd_token] = rec['filename']
        # ======================================================================================

        sample_token_to_lidarseg_path = {}
        for sample_token, sd_token in sample_token_to_sd_token.items():
            if sd_token not in sd_token_to_label_relpath:
                continue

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
        """Load lidarseg labels from file.

        The official lidarseg labels are stored as uint8, one label per point.
        """
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        try:
            label_bytes = self.file_client.get(label_filename)
            labels = np.frombuffer(label_bytes, dtype=np.uint8).copy()
        except ConnectionError:
            mmcv.check_file_exist(label_filename)
            labels = np.fromfile(label_filename, dtype=np.uint8)

        return labels

    def __call__(self, results):
        """Load point-wise lidarseg labels and store them in results.

        Added field:
            results['point_sem_labels'] : np.ndarray [N]
        """
        # ---------------------------------------------------------------------
        # CHANGED: use explicit data_root/version and build the mapping once.
        # ---------------------------------------------------------------------
        if self.sample_token_to_lidarseg_path is None:
            self.sample_token_to_lidarseg_path = self._build_sample_token_to_lidarseg_path()

        # ---------------------------------------------------------------------
        # Use sample_idx (sample token) to find the correct lidarseg file.
        # ---------------------------------------------------------------------
        if 'sample_idx' not in results:
            raise KeyError(
                "'sample_idx' is required in results before LoadLidarSegLabels is called. "
                "Please make sure the dataset provides the sample token."
            )

        sample_token = results['sample_idx']
        if sample_token not in self.sample_token_to_lidarseg_path:
            raise KeyError(
                f'No lidarseg label file found for sample token: {sample_token}'
            )

        labels_path = self.sample_token_to_lidarseg_path[sample_token]
        point_sem_labels = self._load_labels(labels_path)

        # ---------------------------------------------------------------------
        # Sanity check: labels must align with the currently loaded KEYFRAME
        # points. This expects number_of_sweeps = 0.
        # ---------------------------------------------------------------------
        if 'points' not in results:
            raise KeyError(
                "'points' must exist in results before LoadLidarSegLabels is called."
            )

        num_points = results['points'].tensor.shape[0]
        if len(point_sem_labels) != num_points:
            raise ValueError(
                'Mismatch between keyframe points and lidarseg labels: '
                f'{num_points} points vs {len(point_sem_labels)} labels. '
                'This transform expects keyframe-only points (number_of_sweeps = 0).'
            )

        # ---------------------------------------------------------------------
        # Store point-wise semantic labels for later semantic masking.
        # ---------------------------------------------------------------------
        results['point_sem_labels'] = point_sem_labels

        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(data_root={self.data_root}, '
        repr_str += f'version={self.version}, '
        repr_str += f'file_client_args={self.file_client_args})'
        return repr_str
# =====================================================================================



@PIPELINES.register_module()
class LoadAnnotations3D(LoadAnnotations):
    """Load Annotations3D.

    Load instance mask and semantic mask of points and
    encapsulate the items into related fields.

    Args:
        with_bbox_3d (bool, optional): Whether to load 3D boxes.
            Defaults to True.
        with_label_3d (bool, optional): Whether to load 3D labels.
            Defaults to True.
        with_attr_label (bool, optional): Whether to load attribute label.
            Defaults to False.
        with_mask_3d (bool, optional): Whether to load 3D instance masks.
            for points. Defaults to False.
        with_seg_3d (bool, optional): Whether to load 3D semantic masks.
            for points. Defaults to False.
        with_bbox (bool, optional): Whether to load 2D boxes.
            Defaults to False.
        with_label (bool, optional): Whether to load 2D labels.
            Defaults to False.
        with_mask (bool, optional): Whether to load 2D instance masks.
            Defaults to False.
        with_seg (bool, optional): Whether to load 2D semantic masks.
            Defaults to False.
        with_bbox_depth (bool, optional): Whether to load 2.5D boxes.
            Defaults to False.
        poly2mask (bool, optional): Whether to convert polygon annotations
            to bitmasks. Defaults to True.
        seg_3d_dtype (dtype, optional): Dtype of 3D semantic masks.
            Defaults to int64
        file_client_args (dict): Config dict of file clients, refer to
            https://github.com/open-mmlab/mmcv/blob/master/mmcv/fileio/file_client.py
            for more details.
    """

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
        """Private function to load 3D bounding box annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded 3D bounding box annotations.
        """
        results['gt_bboxes_3d'] = results['ann_info']['gt_bboxes_3d']
        results['bbox3d_fields'].append('gt_bboxes_3d')
        return results
    
    def _get_lidar_depth(self, lidar_points, img, lidar2image, lidar2camera):
        pts_img, depth = self._map_pointcloud_to_image(lidar_points=lidar_points, 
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
        lidar_points_pad = np.concatenate((np.array(lidar_points.coord),
                                    np.ones((nbr_points, 1), dtype=np.float32)), axis=1)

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
        """Private function to load 2.5D bounding box annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded 2.5D bounding box annotations.
        """
        if "center2d" in results["ann_info"]:
            results['centers2d'] = results['ann_info']['centers2d']
        if "depths" in results["ann_info"]:
            results['depths'] = results['ann_info']['depths']
        else:
            results["depths"] = []
            for img, lidar2image, lidar2camera in zip(results["img"], 
                                                      results["lidar2image"], 
                                                      results["lidar2camera"]):
                results["depths"].append(self._get_lidar_depth(results["points"], 
                                                               img, 
                                                               lidar2image,
                                                               lidar2camera))
          
        return results

    def _load_labels_3d(self, results):
        """Private function to load label annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded label annotations.
        """
        results['gt_labels_3d'] = results['ann_info']['gt_labels_3d']
        return results

    def _load_attr_labels(self, results):
        """Private function to load label annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded label annotations.
        """
        results['attr_labels'] = results['ann_info']['attr_labels']
        return results

    def _load_masks_3d(self, results):
        """Private function to load 3D mask annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded 3D mask annotations.
        """
        pts_instance_mask_path = results['ann_info']['pts_instance_mask_path']

        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)
        try:
            mask_bytes = self.file_client.get(pts_instance_mask_path)
            pts_instance_mask = np.frombuffer(mask_bytes, dtype=np.int)
        except ConnectionError:
            mmcv.check_file_exist(pts_instance_mask_path)
            pts_instance_mask = np.fromfile(
                pts_instance_mask_path, dtype=np.long)

        results['pts_instance_mask'] = pts_instance_mask
        results['pts_mask_fields'].append('pts_instance_mask')
        return results

    def _load_semantic_seg_3d(self, results):
        """Private function to load 3D semantic segmentation annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing the semantic segmentation annotations.
        """
        pts_semantic_mask_path = results['ann_info']['pts_semantic_mask_path']

        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)
        try:
            mask_bytes = self.file_client.get(pts_semantic_mask_path)
            # add .copy() to fix read-only bug
            pts_semantic_mask = np.frombuffer(
                mask_bytes, dtype=self.seg_3d_dtype).copy()
        except ConnectionError:
            mmcv.check_file_exist(pts_semantic_mask_path)
            pts_semantic_mask = np.fromfile(
                pts_semantic_mask_path, dtype=np.long)

        results['pts_semantic_mask'] = pts_semantic_mask
        results['pts_seg_fields'].append('pts_semantic_mask')
        return results

    def __call__(self, results):
        """Call function to load multiple types annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded 3D bounding box, label, mask and
                semantic segmentation annotations.
        """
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
        """str: Return a string that describes the module."""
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
