"""Project camera-frame points with AGHRI's equidistant fisheye model."""

import torch


def project_equidistant(camera_xyz, intrinsics, coefficients):
    """Return raw-image pixels for [D,B,N,Q,3] camera coordinates.

    intrinsics: [B,N,4,4]; coefficients: [B,N,4] in k1..k4 order.
    The separate caller must still require positive camera depth.
    """
    x, y, z = camera_xyz.unbind(-1)
    radius = torch.sqrt(x * x + y * y)
    theta = torch.atan2(radius, z.clamp_min(1e-6))
    theta2 = theta * theta
    k1, k2, k3, k4 = [coefficients[None, :, :, None, i]
                       for i in range(4)]
    theta_d = theta * (1 + theta2 * (k1 + theta2 *
              (k2 + theta2 * (k3 + theta2 * k4))))
    scale = theta_d / radius.clamp_min(1e-6)
    fx = intrinsics[None, :, :, None, 0, 0]
    fy = intrinsics[None, :, :, None, 1, 1]
    cx = intrinsics[None, :, :, None, 0, 2]
    cy = intrinsics[None, :, :, None, 1, 2]
    return torch.stack((fx * x * scale + cx, fy * y * scale + cy), dim=-1)
