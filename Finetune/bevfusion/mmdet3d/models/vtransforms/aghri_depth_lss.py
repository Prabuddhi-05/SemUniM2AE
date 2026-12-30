"""Depth-guided LSS with raw AGHRI equidistant fisheye calibration.

The learned depth network is the UniM2AE DepthLSSTransform. Only the two
geometric projections are adapted: image frustum to LiDAR and LiDAR points to
the sparse image-depth input.
"""

import torch
from mmcv.runner import force_fp32

from mmdet3d.models.builder import VTRANSFORMS

from .camera_geometry import EQUIDISTANT, inverse_equidistant
from .depth_lss import DepthLSSTransform


@VTRANSFORMS.register_module()
class AGHRIDepthLSSTransform(DepthLSSTransform):
    def __init__(self, *args, distortion_iterations=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.distortion_iterations = int(distortion_iterations)
        if self.distortion_iterations <= 0:
            raise ValueError("distortion_iterations must be positive")

    @staticmethod
    def project_equidistant(camera_xyz, intrinsic, coefficients):
        """Project camera-frame points to raw fisheye image pixels."""
        x, y, z = camera_xyz.unbind(-1)
        radius = torch.sqrt(x * x + y * y)
        theta = torch.atan2(radius, z.clamp_min(1.0e-6))
        theta2 = theta * theta
        k1, k2, k3, k4 = coefficients[:4].unbind(-1)
        theta_d = theta * (
            1 + theta2 * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4))))
        scale = theta_d / radius.clamp_min(1.0e-6)
        u = intrinsic[0, 0] * x * scale + intrinsic[0, 2]
        v = intrinsic[1, 1] * y * scale + intrinsic[1, 2]
        return torch.stack((u, v), dim=-1)

    @force_fp32()
    def get_geometry(
        self,
        camera2lidar_rots,
        camera2lidar_trans,
        intrins,
        post_rots,
        post_trans,
        camera_distortion_models=None,
        camera_distortion_coefficients=None,
        **kwargs,
    ):
        if camera_distortion_models is None or camera_distortion_coefficients is None:
            raise ValueError("AGHRI DepthLSS requires fisheye model codes and coefficients")
        B, N, _ = camera2lidar_trans.shape
        pixels = self.frustum - post_trans.view(B, N, 1, 1, 1, 3)
        pixels = (
            torch.inverse(post_rots)
            .view(B, N, 1, 1, 1, 3, 3)
            .matmul(pixels.unsqueeze(-1))
            .squeeze(-1)
        )
        fx = intrins[..., 0, 0].view(B, N, 1, 1, 1)
        fy = intrins[..., 1, 1].view(B, N, 1, 1, 1)
        cx = intrins[..., 0, 2].view(B, N, 1, 1, 1)
        cy = intrins[..., 1, 2].view(B, N, 1, 1, 1)
        distorted = torch.stack(
            ((pixels[..., 0] - cx) / fx, (pixels[..., 1] - cy) / fy),
            dim=-1,
        )
        undistorted = inverse_equidistant(
            distorted,
            camera_distortion_coefficients[..., :4].view(B, N, 1, 1, 1, 4),
            iterations=self.distortion_iterations,
        )
        rays = torch.cat((undistorted, torch.ones_like(undistorted[..., :1])), dim=-1)
        points = rays * pixels[..., 2:3]
        points = (
            camera2lidar_rots.view(B, N, 1, 1, 1, 3, 3)
            .matmul(points.unsqueeze(-1))
            .squeeze(-1)
        )
        points += camera2lidar_trans.view(B, N, 1, 1, 1, 3)
        if "extra_rots" in kwargs:
            points = (
                kwargs["extra_rots"]
                .view(B, 1, 1, 1, 1, 3, 3)
                .matmul(points.unsqueeze(-1))
                .squeeze(-1)
            )
        if "extra_trans" in kwargs:
            points += kwargs["extra_trans"].view(B, 1, 1, 1, 1, 3)
        return points

    @force_fp32()
    def forward(
        self,
        img,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        metas=None,
        camera_distortion_models=None,
        camera_distortion_coefficients=None,
        **kwargs,
    ):
        del camera2ego, lidar2ego, lidar2image, metas, kwargs
        if camera_distortion_models is None or camera_distortion_coefficients is None:
            raise ValueError("AGHRI DepthLSS requires fisheye calibration metadata")
        B, N = img.shape[:2]
        if tuple(camera_distortion_models.shape) != (B, N):
            raise ValueError("Expected one distortion model code per image")
        if tuple(camera_distortion_coefficients.shape) != (B, N, 8):
            raise ValueError("Expected eight padded distortion coefficients per image")
        if not torch.all(camera_distortion_models == EQUIDISTANT).item():
            raise ValueError("AGHRI fisheye DepthLSS expects equidistant cameras")

        H, W = self.image_size
        depth = torch.zeros(B, N, 1, H, W, device=img.device, dtype=torch.float32)
        for b in range(B):
            # Clone before undoing augmentation: the LiDAR encoder uses the
            # original points later in the same fusion forward pass.
            lidar_xyz = points[b][:, :3].float().clone()
            lidar_aug_rot = lidar_aug_matrix[b, :3, :3]
            lidar_xyz = (lidar_xyz - lidar_aug_matrix[b, :3, 3]) @ torch.inverse(lidar_aug_rot).T
            for c in range(N):
                camera_xyz = (
                    lidar_xyz @ lidar2camera[b, c, :3, :3].T
                    + lidar2camera[b, c, :3, 3]
                )
                pixels = self.project_equidistant(
                    camera_xyz,
                    camera_intrinsics[b, c, :3, :3],
                    camera_distortion_coefficients[b, c],
                )
                homogeneous = torch.cat((pixels, torch.ones_like(pixels[:, :1])), dim=-1)
                augmented = (
                    homogeneous @ img_aug_matrix[b, c, :3, :3].T
                    + img_aug_matrix[b, c, :3, 3]
                )
                u, v = augmented[:, 0], augmented[:, 1]
                z = camera_xyz[:, 2]
                visible = (
                    (z > 0)
                    & torch.isfinite(u)
                    & torch.isfinite(v)
                    & (u >= 0)
                    & (u < W)
                    & (v >= 0)
                    & (v < H)
                )
                depth[b, c, 0, v[visible].long(), u[visible].long()] = z[visible]

        geometry = self.get_geometry(
            camera2lidar[..., :3, :3],
            camera2lidar[..., :3, 3],
            camera_intrinsics[..., :3, :3],
            img_aug_matrix[..., :3, :3],
            img_aug_matrix[..., :3, 3],
            camera_distortion_models=camera_distortion_models,
            camera_distortion_coefficients=camera_distortion_coefficients,
            extra_rots=lidar_aug_matrix[..., :3, :3],
            extra_trans=lidar_aug_matrix[..., :3, 3],
        )
        x = self.get_cam_feats(img, depth)
        x = self.bev_pool(geometry, x)
        return self.downsample(x)
