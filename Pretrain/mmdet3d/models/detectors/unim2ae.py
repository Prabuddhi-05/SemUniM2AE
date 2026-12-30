import torch.nn as nn
import torch
from mmdet.models import DETECTORS
from mmdet3d.models.detectors.dynamic_voxelnet import DynamicVoxelNet, _aghri_trace
from mmdet3d.models.builder import build_backbone, build_head

from mmcv.cnn import build_conv_layer, build_norm_layer
from mmdet3d.models.builder import build_vtransform, build_fuser

import numpy as np

import matplotlib.pyplot as plt


def show_image(image, title=''):
    imagenet_mean = np.array([0.485, 0.456, 0.406])
    imagenet_std = np.array([0.229, 0.224, 0.225])

    # image is [H, W, 3]
    assert image.shape[2] == 3
    plt.imshow(torch.clip((image * imagenet_std + imagenet_mean) * 255, 0, 255).int())
    plt.title(title, fontsize=16)
    plt.axis('off')
    return

def vis_image(ori_img, pred_img, mask, model, out_dir):
    ori_img = model.camera_decoder.patchify(ori_img)
    mean = ori_img.mean(dim=-1, keepdim=True)
    var = ori_img.var(dim=-1, keepdim=True)
    ori_img = model.camera_decoder.unpatchify(ori_img)
    x = torch.einsum('nchw->nhwc', ori_img).detach().cpu()

    # run MAE
    pred_img = pred_img * (var + 1.e-6)**.5 + mean
    y = model.camera_decoder.unpatchify(pred_img)
    y = torch.einsum('nchw->nhwc', y).detach().cpu()

    # visualize the mask
    mask = mask.detach()
    mask = mask.unsqueeze(-1).repeat(1, 1, model.camera_decoder.final_patch_size**2 *3)  # (N, H*W, p*p*3)
    mask = model.camera_decoder.unpatchify(mask)  # 1 is removing, 0 is keeping
    mask = torch.einsum('nchw->nhwc', mask).detach().cpu()

    # masked image
    im_masked = x * (1 - mask)

    # MAE reconstruction pasted with visible patches
    im_paste = x * (1 - mask) + y * mask

    # make the plt figure larger
    plt.rcParams['figure.figsize'] = [24, 12]

    for i in range(x.shape[0]):
        plt.subplot(6, 4, i*4+1)
        show_image(x[i], "original")

        plt.subplot(6, 4, i*4+2)
        show_image(im_masked[i], "masked")

        plt.subplot(6, 4, i*4+3)
        show_image(y[i], "reconstruction")

        plt.subplot(6, 4, i*4+4)
        show_image(im_paste[i], "reconstruction + visible")

    plt.savefig(f"{out_dir}.png")


@DETECTORS.register_module()
class UniM2AE(DynamicVoxelNet):
    def __init__(self, 
                 voxel_layer, 
                 voxel_encoder, 
                 middle_encoder, 
                 backbone,
                 fusion_module,
                 camera_backbone,
                 camera_vtransform,
                 camera_decoder=None,
                 # ========================= NEW PART FOR METHOD 2: DECODER-SIDE POINT SEMANTIC BRANCH =========================
                 semantic_head=None,
                 semantic_attachment='decoder',
                 # ============================================================================================================
                 neck=None, 
                 bbox_head=None, 
                 train_cfg=None, 
                 test_cfg=None, 
                 pretrained=None, 
                 init_cfg=None, 
                 freeze=None,
                 ):
        super(UniM2AE, self).__init__(
            voxel_layer=voxel_layer, 
            voxel_encoder=voxel_encoder, 
            middle_encoder=middle_encoder, 
            backbone=backbone, 
            neck=neck, 
            bbox_head=bbox_head, 
            train_cfg=train_cfg, 
            test_cfg=test_cfg, 
            pretrained=pretrained, 
            init_cfg=init_cfg, 
            freeze=freeze,
            )
        self.init_weights()

        self.camera_encoder = nn.ModuleDict(
            {
                "backbone": build_backbone(camera_backbone),
                "vtransform": build_vtransform(camera_vtransform),
            }
        )
        self.relu = nn.ReLU(inplace=True)
        self.camera_decoder = build_head(camera_decoder)

        # ========================= NEW PART FOR METHOD 2: DECODER-SIDE POINT SEMANTIC BRANCH =========================
        self.semantic_head = build_head(semantic_head) if semantic_head is not None else None
        if semantic_attachment not in ('decoder', 'post_mmim'):
            raise ValueError('semantic_attachment must be decoder or post_mmim')
        self.semantic_attachment = semantic_attachment
        # ============================================================================================================

        self.fusion_module = build_fuser(fusion_module)

        norm_cfg=dict(type='GN', num_groups=16, requires_grad=True)
        self.deblock_lidar = nn.Sequential(
                build_conv_layer(
                dict(type='Conv3d', bias=False),
                in_channels=128,
                out_channels=192,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            build_norm_layer(norm_cfg, 192)[1],
            nn.ReLU(inplace=True),
        )

    # ========================= NEW PART FOR MERGED METHOD 2 + CLASS-AWARE MASKING =========================
    def extract_feat(self, points, img_metas, point_sem_labels=None, point_sem_valid_mask=None, sample_idx=None):
        lidar_x = super().extract_feat(
            points,
            img_metas,
            point_sem_labels=point_sem_labels,
            point_sem_valid_mask=point_sem_valid_mask,
            sample_idx=sample_idx
        )[1]
        _aghri_trace('unim2ae_lidar_features:done', lidar_x[0]['output'])
        lidar_volume_embed = self.deblock_lidar(lidar_x[0]['output'])
        _aghri_trace('lidar_volume:done', lidar_volume_embed)

        return lidar_x, lidar_volume_embed
    # ======================================================================================================

    # ========================= NEW PART FOR METHOD 2: DECODER-SIDE POINT SEMANTIC BRANCH =========================
    def _flatten_bzyx_indices(self, coors):
        """Flatten [b, z, y, x] coordinates into unique voxel ids."""
        vx, vy, vz = self.middle_encoder.sparse_shape
        return (
            coors[:, 0].long() * (vz * vy * vx) +
            coors[:, 1].long() * (vy * vx) +
            coors[:, 2].long() * vx +
            coors[:, 3].long()
        )

    # ========================= NEW PART FOR METHOD 2: DEBUG SHAPE PRINTS FOR POINT SEMANTIC BRANCH =========================
    def _debug_print(self, *args):
        """Print only from rank 0 when distributed is initialized."""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() == 0:
                print(*args)
        else:
            print(*args)
    # ======================================================================================================================

    def _build_decoder_semantic_inputs(self, decoder_feat, lidar_x):
        """Build decoder-side point-wise semantic inputs for both masked and
        unmasked real voxels.

        Method 2 idea:
            - use the RAW decoder voxel features before they are overwritten
            - map each original point to its decoder voxel feature
            - concatenate local point offsets
            - supervise points from both masked and unmasked real voxels

        Returns:
            point_semantic_inputs: [N_valid_points, C + 3]
            point_sem_labels:      [N_valid_points]
            point_sem_valid_mask:  [N_valid_points]
        """
        if self.semantic_head is None:
            return None, None, None

        aux = getattr(self, 'pointwise_semantic_aux', None)
        if aux is None:
            return None, None, None

        low_level_point_feature = aux.get('low_level_point_feature', None)
        point_coors = aux.get('point_coors', None)
        point_sem_labels = aux.get('point_sem_labels', None)
        point_sem_valid_mask = aux.get('point_sem_valid_mask', None)

        if low_level_point_feature is None or point_coors is None:
            return None, None, None

        if point_sem_labels is None:
            return None, None, None

        decoder_info = lidar_x[0]
        decoder_voxel_coors = decoder_info['voxel_coors']
        device = decoder_voxel_coors.device

        # ========================= NEW PART FOR METHOD 2: SHAPE SAFETY FOR POINT SEMANTIC BRANCH =========================
        # Force all point-wise tensors to the exact shapes expected by the
        # boolean masking and gather logic below. This avoids accidental
        # broadcasting such as [N, 1] & [N], which can explode into [N, N]
        # and cause massive CUDA OOM during indexing.
        decoder_feat = decoder_feat.to(device=device)
        decoder_feat = decoder_feat.reshape(-1, decoder_feat.shape[-1])

        low_level_point_feature = low_level_point_feature.to(device=device)
        low_level_point_feature = low_level_point_feature.reshape(-1, low_level_point_feature.shape[-1])

        point_coors = point_coors.to(device=device, dtype=torch.long)
        point_coors = point_coors.reshape(-1, point_coors.shape[-1])

        point_sem_labels = point_sem_labels.to(device=device, dtype=torch.long)
        point_sem_labels = point_sem_labels.reshape(-1)

        if point_sem_valid_mask is None:
            point_sem_valid_mask = point_sem_labels >= 0
        else:
            point_sem_valid_mask = point_sem_valid_mask.to(device=device, dtype=torch.bool)
            point_sem_valid_mask = point_sem_valid_mask.reshape(-1)

        assert low_level_point_feature.ndim == 2, f"Expected low_level_point_feature [N, C], got {low_level_point_feature.shape}"
        assert point_coors.ndim == 2, f"Expected point_coors [N, 4], got {point_coors.shape}"
        assert point_sem_labels.ndim == 1, f"Expected point_sem_labels [N], got {point_sem_labels.shape}"
        assert point_sem_valid_mask.ndim == 1, f"Expected point_sem_valid_mask [N], got {point_sem_valid_mask.shape}"

        num_points = point_coors.shape[0]
        assert low_level_point_feature.shape[0] == num_points,             f"low_level_point_feature and point_coors length mismatch: {low_level_point_feature.shape[0]} vs {num_points}"
        assert point_sem_labels.shape[0] == num_points,             f"point_sem_labels and point_coors length mismatch: {point_sem_labels.shape[0]} vs {num_points}"
        assert point_sem_valid_mask.shape[0] == num_points,             f"point_sem_valid_mask and point_coors length mismatch: {point_sem_valid_mask.shape[0]} vs {num_points}"
        # ==================================================================================================================

        ignore_index = getattr(self.semantic_head, 'ignore_index', -1)

        point_ids = self._flatten_bzyx_indices(point_coors)
        voxel_ids = self._flatten_bzyx_indices(decoder_voxel_coors)

        lookup_size = int(torch.max(torch.cat([point_ids, voxel_ids])).item()) + 1
        voxel_lookup = point_ids.new_full((lookup_size,), -1)
        voxel_lookup[voxel_ids] = torch.arange(
            voxel_ids.shape[0], device=device, dtype=point_ids.dtype
        )

        point_to_voxel_rows = voxel_lookup[point_ids]
        point_to_voxel_rows = point_to_voxel_rows.reshape(-1)
        has_matching_voxel = point_to_voxel_rows >= 0
        has_matching_voxel = has_matching_voxel.reshape(-1)

        decoder_real_mask = torch.zeros(
            decoder_voxel_coors.shape[0], device=device, dtype=torch.bool
        )
        decoder_real_mask[decoder_info['dec2masked_idx'].long()] = True
        decoder_real_mask[decoder_info['dec2unmasked_idx'].long()] = True

        has_matching_real_voxel = has_matching_voxel.clone()
        if has_matching_voxel.any():
            has_matching_real_voxel[has_matching_voxel] = decoder_real_mask[
                point_to_voxel_rows[has_matching_voxel].long()
            ]

        # ========================= NEW PART FOR METHOD 2: SHAPE SAFETY FOR POINT SEMANTIC BRANCH =========================
        assert has_matching_real_voxel.ndim == 1, f"Expected has_matching_real_voxel [N], got {has_matching_real_voxel.shape}"
        assert has_matching_real_voxel.shape[0] == point_sem_valid_mask.shape[0] == point_sem_labels.shape[0],             "Mask tensors must all have the same 1D length before boolean combination."
        # ==================================================================================================================

        final_valid_mask = has_matching_real_voxel & point_sem_valid_mask & (point_sem_labels != ignore_index)

        if final_valid_mask.sum() == 0:
            return None, None, None

        gathered_context = decoder_feat[point_to_voxel_rows[final_valid_mask].long()]

        # low_level_point_feature layout from SSTInputLayer comment:
        # [x, y, z, I, cl_x, cl_y, cl_z, ce_x, ce_y, ce_z]
        point_offsets = low_level_point_feature[:, 7:10]
        point_offsets = point_offsets[final_valid_mask].to(gathered_context.dtype)

        point_semantic_inputs = torch.cat([gathered_context, point_offsets], dim=1)

        # ========================= NEW PART FOR METHOD 2: DEBUG SHAPE PRINTS FOR POINT SEMANTIC BRANCH =========================
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] decoder_feat shape:", tuple(decoder_feat.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] low_level_point_feature shape:", tuple(low_level_point_feature.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] point_coors shape:", tuple(point_coors.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] point_sem_labels shape:", tuple(point_sem_labels.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] point_sem_valid_mask shape:", tuple(point_sem_valid_mask.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] decoder_voxel_coors shape:", tuple(decoder_voxel_coors.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] point_to_voxel_rows shape:", tuple(point_to_voxel_rows.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] final_valid_mask shape:", tuple(final_valid_mask.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] gathered_context shape:", tuple(gathered_context.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] point_offsets shape:", tuple(point_offsets.shape))
        self._debug_print("[DEBUG][_build_decoder_semantic_inputs] point_semantic_inputs shape:", tuple(point_semantic_inputs.shape))
        # ======================================================================================================================

        point_sem_labels = point_sem_labels[final_valid_mask]
        point_sem_valid_mask = torch.ones_like(point_sem_labels, dtype=torch.bool, device=point_sem_labels.device)

        return point_semantic_inputs, point_sem_labels, point_sem_valid_mask
    # ============================================================================================================

    def _build_post_mmim_semantic_inputs(self, lidar_proj_feat, lidar_x):
        """Map labeled points to post-MMIM LiDAR features, then add XYZ offsets.

        This preserves the earlier post-MMIM ablation. Only points matching a
        post-MMIM voxel receive semantic supervision.
        """
        aux = getattr(self, 'pointwise_semantic_aux', None)
        if aux is None:
            return None, None, None

        low_level_point_feature = aux.get('low_level_point_feature')
        point_coors = aux.get('point_coors')
        point_sem_labels = aux.get('point_sem_labels')
        point_sem_valid_mask = aux.get('point_sem_valid_mask')
        if low_level_point_feature is None or point_coors is None or point_sem_labels is None:
            return None, None, None

        voxel_coors = lidar_x[0]['voxel_coors']
        device = voxel_coors.device
        point_coors = point_coors.to(device=device, dtype=torch.long).reshape(-1, 4)
        point_sem_labels = point_sem_labels.to(device=device, dtype=torch.long).reshape(-1)
        low_level_point_feature = low_level_point_feature.to(device=device)
        if point_sem_valid_mask is None:
            point_sem_valid_mask = point_sem_labels >= 0
        else:
            point_sem_valid_mask = point_sem_valid_mask.to(device=device, dtype=torch.bool).reshape(-1)
        if not (len(point_coors) == len(point_sem_labels) == len(point_sem_valid_mask)
                == len(low_level_point_feature)):
            raise ValueError('Post-MMIM point features and semantic labels must align')

        point_ids = self._flatten_bzyx_indices(point_coors)
        voxel_ids = self._flatten_bzyx_indices(voxel_coors)
        lookup_size = int(torch.max(torch.cat([point_ids, voxel_ids])).item()) + 1
        voxel_lookup = point_ids.new_full((lookup_size,), -1)
        voxel_lookup[voxel_ids] = torch.arange(
            len(voxel_ids), device=device, dtype=voxel_ids.dtype)
        point_to_voxel_rows = voxel_lookup[point_ids]
        valid = ((point_to_voxel_rows >= 0) & point_sem_valid_mask
                 & (point_sem_labels != self.semantic_head.ignore_index))
        if not valid.any():
            return None, None, None

        gathered_context = lidar_proj_feat[point_to_voxel_rows[valid]]
        point_offsets = low_level_point_feature[valid, 7:10].to(gathered_context.dtype)
        semantic_inputs = torch.cat([gathered_context, point_offsets], dim=1)
        semantic_labels = point_sem_labels[valid]
        semantic_valid_mask = torch.ones_like(semantic_labels, dtype=torch.bool)
        return semantic_inputs, semantic_labels, semantic_valid_mask

    @torch.no_grad()
    def test_pretrain(self, img, 
                      points, 
                      img_metas,
                      out_dir,
                      point_sem_labels=None,
                      point_sem_valid_mask=None,
                      # ========================= NEW PART FOR MERGED METHOD 2 + CLASS-AWARE MASKING =========================
                      sample_idx=None):
                      # ======================================================================================================
        """Test function without augmentaiton."""
        batch_size = len(points)
        vx, vy, vz = self.middle_encoder.sparse_shape

        lidar_x, lidar_volume_embed = self.extract_feat(
            points,
            img_metas,
            point_sem_labels=point_sem_labels,
            point_sem_valid_mask=point_sem_valid_mask,
            sample_idx=sample_idx
        )

        B, N, C, H, W = img.size()
        img = img.view(B * N, C, H, W)
        camera_x, camera_mask, camera_ids_restore = self.camera_encoder["backbone"](img, camera_only=True)
        camera_volume_embed, camera_x = self.camera_encoder["vtransform"](
            camera_x, 
            (B, N, C, H, W),
            camera_ids_restore, 
            img_metas,
        )

        cam_proj_feat, lidar_proj_feat = self.fusion_module(
            [lidar_volume_embed, camera_volume_embed], 
            lidar_x,
            img_metas
        )

        cam_pred = self.relu(cam_proj_feat + camera_x.view(B*N, -1, H//32, W//32))
        cam_pred = cam_pred.flatten(2).permute(0, 2, 1)
        cam_pred = self.camera_decoder(cam_pred, camera_ids_restore)

        lidar_x[0]['output'] = lidar_proj_feat

        vis_image(img, cam_pred, camera_mask, self, out_dir)

        outs = self.bbox_head(lidar_x[0], show=True)
        pred_dict = outs[0]
        voxel_coors = pred_dict["voxel_coors"]
        masked_voxel_coors = pred_dict["masked_voxel_coors"]
        unmasked_voxel_coors = pred_dict["unmasked_voxel_coors"]

        occupied = None
        if "pred_occupied" in pred_dict:
            occupied = -torch.ones((batch_size, vx, vy), dtype=torch.long, device=pred_dict["pred_occupied"].device)
            index = (voxel_coors[:, 0], voxel_coors[:, 3], voxel_coors[:, 2])  # b ,x, y
            unmasked_index = (
                unmasked_voxel_coors[:, 0], unmasked_voxel_coors[:, 3], unmasked_voxel_coors[:, 2])
            gt_occupied = pred_dict["gt_occupied"].long()+1  # 1 -> real voxel, 2 -> fake voxel
            occupied[index] = 2 * gt_occupied  # 2 -> real voxel, 4 -> fake voxel
            occupied[unmasked_index] -= 2  # 0 -> unmasked voxels 2 -> masked voxel, 4 -> fake voxel
            occupied[index] += (torch.sigmoid(pred_dict["pred_occupied"]) + 0.5).long()
            # 0 -> unmasked voxel predicted as real,
            # 1 -> unmasked voxel predicted as fake,
            # 2 -> masked voxel predicted as real,
            # 3 -> masked voxel predicted as fake,
            # 4 -> fake voxel predicted as real,
            # 5 -> fake voxel predicted as fake

        gt_num_points = None
        diff_num_points = None
        if "pred_num_points_masked" in pred_dict:
            device = pred_dict["pred_num_points_masked"].device
            gt_num_points = torch.zeros((batch_size, vx, vy), dtype=torch.long, device=device)
            diff_num_points = torch.zeros((batch_size, vx, vy), dtype=torch.float, device=device)
            index = (masked_voxel_coors[:, 0], masked_voxel_coors[:, 3], masked_voxel_coors[:, 2])  # b ,x, y
            pred_num_points_masked = pred_dict["pred_num_points_masked"]
            gt_num_points_masked = pred_dict["gt_num_points_masked"]
            gt_num_points[index] = gt_num_points_masked.long()
            diff_num_points[index] = gt_num_points_masked.float()-pred_num_points_masked
        if "pred_num_points_unmasked" in pred_dict:
            device = pred_dict["pred_num_points_unmasked"].device
            gt_num_points = torch.zeros((batch_size, vx, vy), dtype=torch.long, device=device) if gt_num_points is None else gt_num_points
            diff_num_points = torch.zeros((batch_size, vx, vy), dtype=torch.float, device=device) if diff_num_points is None else diff_num_points
            index = (unmasked_voxel_coors[:, 0], unmasked_voxel_coors[:, 3], unmasked_voxel_coors[:, 2])  # b ,x, y
            pred_num_points_unmasked = pred_dict["pred_num_points_unmasked"]
            gt_num_points_unmasked = pred_dict["gt_num_points_unmasked"]
            gt_num_points[index] = gt_num_points_unmasked.long()
            diff_num_points[index] = gt_num_points_unmasked.float() - pred_num_points_unmasked

        points = []
        batch = []
        gt_points_unmasked = None
        if "pred_points_masked" in pred_dict:
            pred_points_masked = pred_dict["pred_points_masked"].clone()  # M, num_chamfer_points, 3
            M, n, C = pred_points_masked.shape
            x_shift = (masked_voxel_coors[:, 3].type_as(pred_points_masked) * self.voxel_encoder.vx + self.voxel_encoder.x_offset)  # M
            y_shift = (masked_voxel_coors[:, 2].type_as(pred_points_masked) * self.voxel_encoder.vy + self.voxel_encoder.y_offset)  # M
            z_shift = (masked_voxel_coors[:, 1].type_as(pred_points_masked) * self.voxel_encoder.vz + self.voxel_encoder.z_offset)  # M
            shift = torch.cat([x_shift.unsqueeze(-1), y_shift.unsqueeze(-1), z_shift.unsqueeze(-1)], dim=1).view(-1, 1, 3)
            pred_points_masked[..., 0] = pred_points_masked[..., 0] * self.voxel_encoder.vx / 2  # [-1, 1] -> [voxel_encoder.vx/2, voxel_encoder.vx/2]
            pred_points_masked[..., 1] = pred_points_masked[..., 1] * self.voxel_encoder.vy / 2  # [-1, 1] -> [voxel_encoder.vy/2, voxel_encoder.vy/2]
            pred_points_masked[..., 2] = pred_points_masked[..., 2] * self.voxel_encoder.vz / 2  # [-1, 1] -> [voxel_encoder.vz/2, voxel_encoder.vz/2]
            batch.append(masked_voxel_coors[:, 0].view(-1, 1).repeat(1, n).view(-1))

            gt_points_unmasked = pred_dict["gt_points_unmasked"].clone()
            gt_points_unmasked[..., 0] = gt_points_unmasked[..., 0] * self.voxel_encoder.vx / 2  # [-1, 1] -> [voxel_encoder.vx/2, voxel_encoder.vx/2]
            gt_points_unmasked[..., 1] = gt_points_unmasked[..., 1] * self.voxel_encoder.vy / 2  # [-1, 1] -> [voxel_encoder.vy/2, voxel_encoder.vy/2]
            gt_points_unmasked[..., 2] = gt_points_unmasked[..., 2] * self.voxel_encoder.vz / 2  # [-1, 1] -> [voxel_encoder.vz/2, voxel_encoder.vz/2]
            x_shift_m = (unmasked_voxel_coors[:, 3].type_as(pred_points_masked) * self.voxel_encoder.vx + self.voxel_encoder.x_offset)  # M
            y_shift_m = (unmasked_voxel_coors[:, 2].type_as(pred_points_masked) * self.voxel_encoder.vy + self.voxel_encoder.y_offset)  # M
            z_shift_m = (unmasked_voxel_coors[:, 1].type_as(pred_points_masked) * self.voxel_encoder.vz + self.voxel_encoder.z_offset)  # M
            shift_m = torch.cat([x_shift_m.unsqueeze(-1), y_shift_m.unsqueeze(-1), z_shift_m.unsqueeze(-1)], dim=1).view(-1, 1, 3)
            gt_points_unmasked = gt_points_unmasked + shift_m

            points.append((pred_points_masked + shift).reshape(-1, 3))
            points.append(gt_points_unmasked.reshape(-1, 3))

        if "pred_points_unmasked" in pred_dict:
            pred_points_unmasked = pred_dict["pred_points_unmasked"]  # N-M, num_chamfer_points, 3
            M, n, C = pred_points_unmasked.shape
            x_shift = unmasked_voxel_coors[:, 3].type_as(pred_points_unmasked) * self.voxel_encoder.vx + self.voxel_encoder.x_offset  # M
            y_shift = unmasked_voxel_coors[:, 2].type_as(pred_points_unmasked) * self.voxel_encoder.vy + self.voxel_encoder.y_offset  # M
            z_shift = unmasked_voxel_coors[:, 1].type_as(pred_points_unmasked) * self.voxel_encoder.vz + self.voxel_encoder.z_offset  # M
            shift = torch.cat([x_shift.unsqueeze(-1), y_shift.unsqueeze(-1), z_shift.unsqueeze(-1)], dim=1).view(-1, 1, 3)
            batch.append(unmasked_voxel_coors[:, 0].view(-1, 1).repeat(1, n).view(-1))
            points.append((pred_points_unmasked + shift).reshape(-1, 3))
        points = torch.cat(points, dim=0) if points else None
        batch = torch.cat(batch, dim=0) if batch else None

        return {
            "occupied_bev": occupied,
            "gt_num_points_bev": gt_num_points,
            "diff_num_points_bev": diff_num_points,
            "points": points,
            "points_batch": batch,
            "gt_points": pred_dict["gt_points"],
            "gt_points_unmasked": gt_points_unmasked,
            "gt_points_batch":  pred_dict["gt_point_coors"][:, 0],
            "point_cloud_range": self.voxel_encoder.point_cloud_range,
            "voxel_shape": (self.voxel_encoder.vx, self.voxel_encoder.vy, self.voxel_encoder.vz)
        }

    def forward(self,
                img,
                points,
                img_metas,
                return_loss=True, 
                pretrain=False,
                out_dir=None,
                # ========================= NEW PART FOR METHOD 2: DECODER-SIDE POINT SEMANTIC BRANCH =========================
                point_sem_labels=None,
                point_sem_valid_mask=None,
                # ========================= NEW PART FOR MERGED METHOD 2 + CLASS-AWARE MASKING =========================
                sample_idx=None,
                # ============================================================================================================
                **kwargs,
                ):

        if return_loss:
            _aghri_trace('unim2ae_forward:start')
            lidar_x, lidar_volume_embed = self.extract_feat(
                points,
                img_metas,
                point_sem_labels=point_sem_labels,
                point_sem_valid_mask=point_sem_valid_mask,
                sample_idx=sample_idx
            )

            B, N, C, H, W = img.size()
            img = img.view(B * N, C, H, W)
            camera_x, camera_mask, camera_ids_restore = self.camera_encoder["backbone"](img, camera_only=True)
            _aghri_trace('camera_backbone:done', img)
            camera_volume_embed, camera_x = self.camera_encoder["vtransform"](
                camera_x, 
                (B, N, C, H, W),
                camera_ids_restore, 
                img_metas
            )
            _aghri_trace('camera_volume:done', camera_volume_embed)

            # ========================= NEW PART FOR METHOD 2: USE RAW DECODER FEATURE FOR POINT SEMANTIC SUPERVISION =========================
            # Keep a copy of the raw decoder feature BEFORE it is replaced by
            # lidar_proj_feat. This is the feature source used for the
            # decoder-side point semantic branch.
            #decoder_semantic_feat = lidar_x[0]['output']
            decoder_semantic_feat = lidar_x[0]['voxel_feats']
            # ========================= NEW PART FOR METHOD 2: DEBUG SHAPE PRINTS FOR POINT SEMANTIC BRANCH =========================
            self._debug_print("[DEBUG][forward] raw decoder_semantic_feat shape:", tuple(decoder_semantic_feat.shape))
            # ================================================================================================================================
            # ================================================================================================================================

            cam_proj_feat, lidar_proj_feat = self.fusion_module(
                [lidar_volume_embed, camera_volume_embed], 
                lidar_x,
                img_metas
            )
            _aghri_trace('mmim:done', lidar_proj_feat)

            # ========================= NEW PART FOR METHOD 2: DEBUG SHAPE PRINTS FOR POINT SEMANTIC BRANCH =========================
            self._debug_print("[DEBUG][forward] lidar_proj_feat shape:", tuple(lidar_proj_feat.shape))
            # ======================================================================================================================
            cam_pred = self.relu(cam_proj_feat + camera_x.view(B*N, -1, H//32, W//32))
            cam_pred = cam_pred.flatten(2).permute(0, 2, 1)
            cam_pred = self.camera_decoder(cam_pred, camera_ids_restore)

            # ========================= NEW PART FOR METHOD 2: DECODER-SIDE POINT SEMANTIC BRANCH =========================
            # Semantic supervision is attached to the RAW decoder voxel
            # features before they are overwritten for reconstruction, but the
            # prediction unit is still point-wise. So each point gathers its
            # decoder voxel feature, concatenates the local offset, and predicts
            # per-point logits for both masked and unmasked real voxels.
            if self.semantic_head is not None:
                semantic_stats = {}
                if self.semantic_attachment == 'post_mmim':
                    semantic_inputs, semantic_labels, semantic_valid_mask = \
                        self._build_post_mmim_semantic_inputs(lidar_proj_feat, lidar_x)
                    empty_loss_source = lidar_proj_feat
                else:
                    semantic_inputs, semantic_labels, semantic_valid_mask = \
                        self._build_decoder_semantic_inputs(decoder_semantic_feat, lidar_x)
                    empty_loss_source = decoder_semantic_feat

                if semantic_inputs is not None:
                    # ========================= NEW PART FOR METHOD 2: DEBUG SHAPE PRINTS FOR POINT SEMANTIC BRANCH =========================
                    self._debug_print("[DEBUG][forward] semantic_inputs shape before head:", tuple(semantic_inputs.shape))
                    # ======================================================================================================================
                    semantic_logits = self.semantic_head(semantic_inputs)
                    semantic_loss = self.semantic_head.loss(
                        semantic_logits,
                        semantic_labels,
                        valid_mask=semantic_valid_mask
                    )
                    _aghri_trace('semantic_loss:done', semantic_loss)
                    if self.semantic_head.num_classes == 2:
                        # Weak-label diagnostics: these show class collapse,
                        # not independent point-level segmentation accuracy.
                        with torch.no_grad():
                            target_human = semantic_labels == 1
                            predicted_human = semantic_logits.argmax(dim=1) == 1
                            human_count = target_human.sum()
                            semantic_stats = {
                                'semantic_supervised_points': semantic_labels.new_tensor(
                                    semantic_labels.numel(), dtype=torch.float32),
                                'semantic_human_points': human_count.float(),
                                'semantic_pred_human_fraction': predicted_human.float().mean(),
                                'semantic_pseudo_human_recall': (
                                    (predicted_human & target_human).sum().float()
                                    / human_count.clamp(min=1).float()),
                            }
                else:
                    semantic_loss = empty_loss_source.sum() * 0.0
                    # Keep every semantic-head parameter in the DDP graph on
                    # a rank whose sample has only ignored point labels.
                    for parameter in self.semantic_head.parameters():
                        semantic_loss = semantic_loss + parameter.sum() * 0.0
                    if self.semantic_head.num_classes == 2:
                        semantic_stats = {
                            'semantic_supervised_points': empty_loss_source.new_zeros(()),
                            'semantic_human_points': empty_loss_source.new_zeros(()),
                            'semantic_pred_human_fraction': empty_loss_source.new_zeros(()),
                            'semantic_pseudo_human_recall': empty_loss_source.new_zeros(()),
                        }
            # ============================================================================================================

            lidar_x[0]['output'] = lidar_proj_feat

            lidar_pred = self.bbox_head(lidar_x[0])
            losses = self.bbox_head.loss(*lidar_pred)
            losses['camera_loss'] = self.camera_decoder.forward_loss(img, cam_pred, camera_mask)
            _aghri_trace('reconstruction_losses:done', losses['camera_loss'])

            # ========================= NEW PART FOR METHOD 2: DECODER-SIDE POINT SEMANTIC BRANCH =========================
            if self.semantic_head is not None:
                losses['loss_semantic'] = semantic_loss
                losses.update(semantic_stats)
            # ============================================================================================================

            return losses

        elif pretrain:
            for var, name in [(points, 'points'), (img_metas, 'img_metas')]:
                if not isinstance(var, list):
                    raise TypeError('{} must be a list, but got {}'.format(
                        name, type(var)))

            img = [img] if img is None else img
            return self.test_pretrain(
                img[0],
                points[0],
                img_metas[0],
                out_dir,
                point_sem_labels=point_sem_labels,
                point_sem_valid_mask=point_sem_valid_mask,
                sample_idx=sample_idx
            )

        else:
            for var, name in [(points, 'points'), (img_metas, 'img_metas')]:
                if not isinstance(var, list):
                    raise TypeError('{} must be a list, but got {}'.format(
                        name, type(var)))

            num_augs = len(points)
            if num_augs != len(img_metas):
                raise ValueError(
                    'num of augmentations ({}) != num of image meta ({})'.format(
                        len(points), len(img_metas)))

            if num_augs == 1:
                img = [img] if img is None else img
                return self.simple_test(points[0], img_metas[0], img[0])
            else:
                return self.aug_test(points, img_metas, img)
