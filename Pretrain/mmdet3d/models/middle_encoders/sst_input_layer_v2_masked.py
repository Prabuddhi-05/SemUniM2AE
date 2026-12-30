import os
import torch
from mmcv.runner import auto_fp16

from . import SSTInputLayerV2
from ..builder import MIDDLE_ENCODERS
from mmdet3d.ops import get_inner_win_inds


@MIDDLE_ENCODERS.register_module()
class SSTInputLayerV2Masked(SSTInputLayerV2):
    """
    This is one of the core class of SST, converting the output of voxel_encoder to SST input.
    There are 3 things to be done in this class:
    1. Regional Grouping: assign window indices to each voxel.
    2. Voxel drop and region batching: see our paper for detail.
    3. Pre-computing the transformation information for converting flat features ([N x C])
       to region features ([R, T, C]). R is the number of regions containing at most T tokens.

    Main args:
        drop_info (dict): drop configuration for region batching.
        window_shape (tuple[int]): (num_x, num_y). Each window is divided to num_x * num_y pillars.
        shift_list (list[tuple]): [(shift_x, shift_y), ].
        debug: apply strong assertion for developing.
    """

    def __init__(self,
        drop_info,
        window_shape,
        sparse_shape,
        voxel_size,
        shuffle_voxels=True,
        debug=True,
        normalize_pos=False,
        pos_temperature=10000,
        mute=False,
        masking_ratio=0.7,
        drop_points_th=100,
        pred_dims=3,
        fake_voxels_ratio=0.1,
        use_chamfer=True,
        use_num_points=True,
        use_fake_voxels=True,
        masked_window_shape=None,

        # -------------------- semantic / priority masking --------------------
        semantic_masking=False,
        priority_masking=False,

        # Backward-compatible single-class masking args
        target_class_name=None,
        target_class_id=None,
        target_class_threshold=1,

        # Global final masked ratio
        target_total_mask_ratio=0.7,

        # Priority groups
        high_priority_ids=(2, 3, 4, 6, 18, 17),        # pedestrian, construction_vehicle, car
        medium_priority_ids=(21, 23, 15, 16, 12, 9),  # motorcycle, truck, bus, traffic_cone, barrier
        low_priority_ids=(22, 14),                    # trailer, bicycle
        background_ids=(0, 1, 5, 7, 8, 10, 11, 13, 19, 20,
                        24, 25, 26, 27, 28, 29, 30, 31),

        # Relative priority weights / scales
        high_priority_weight=0.75,
        medium_priority_weight=0.95,
        low_priority_weight=1.05,
        background_weight=1.20,

        debug_semantic_masking=False,
        debug_print_limit=1,
    ):
        super().__init__(
            drop_info,
            window_shape,
            sparse_shape,
            shuffle_voxels=shuffle_voxels,
            debug=debug,
            normalize_pos=normalize_pos,
            pos_temperature=pos_temperature,
            mute=mute,
        )
        self.masking_ratio = masking_ratio
        self.drop_points_th = drop_points_th
        self.pred_dims = pred_dims
        self.voxel_size = voxel_size
        self.fake_voxel_ratio = fake_voxels_ratio
        self.use_chamfer = use_chamfer
        self.use_num_points = use_num_points
        self.use_fake_voxels = use_fake_voxels
        self.masked_window_shape = masked_window_shape
        self.unmasked_window_shape = window_shape

        # semantic / priority masking
        self.semantic_masking = semantic_masking
        self.priority_masking = priority_masking

        # backward-compatible single-class fields
        self.target_class_name = target_class_name
        self.target_class_id = target_class_id
        self.target_class_threshold = target_class_threshold

        self.target_total_mask_ratio = float(target_total_mask_ratio)

        # priority groups
        self.high_priority_ids = tuple(int(x) for x in high_priority_ids)
        self.medium_priority_ids = tuple(int(x) for x in medium_priority_ids)
        self.low_priority_ids = tuple(int(x) for x in low_priority_ids)
        self.background_ids = tuple(int(x) for x in background_ids)

        # priority weights / scales
        self.high_priority_weight = float(high_priority_weight)
        self.medium_priority_weight = float(medium_priority_weight)
        self.low_priority_weight = float(low_priority_weight)
        self.background_weight = float(background_weight)

        self.debug_semantic_masking = debug_semantic_masking
        self.debug_print_limit = debug_print_limit
        self._debug_print_count = 0

        assert use_chamfer or use_num_points or use_fake_voxels, \
            "Need to use at least one of chamfer, num_points, and fake_voxels"

    @auto_fp16(apply_to=('voxel_feat', ))
    def forward(self, voxel_feats, voxel_coors, low_level_point_feature, point_coors,
                point_sem_labels=None, point_sem_valid_mask=None, sample_idx=None, batch_size=None):
        """
        Args:
            voxel_feats: shape=[N, C], N is the voxel num in the batch.
            voxel_coors: shape=[N, 4], [b, z, y, x], voxel coordinate for each voxel.
            low_level_point_feature: shape=[Np, 10]
            point_coors: shape=[Np, 4], [b, z, y, x], voxel coordinate for each point.
            point_sem_labels: shape=[Np], point-wise semantic labels aligned with point_coors.
            point_sem_valid_mask: shape=[Np], True/1 for points with valid keyframe semantic labels,
                                  False/0 for sweep-only unlabeled points.
            sample_idx: optional sample identifier for debug printing.
        """
        batch_size = int(voxel_coors[:, 0].max().item()) + 1
        device = voxel_feats.device

        def trace(stage):
            if os.environ.get('AGHRI_PRETRAIN_TRACE') == '1':
                torch.cuda.synchronize(device)
                print('[aghri-pretrain-trace] rank=%s stage=%s' %
                      (os.environ.get('RANK', '?'), stage), flush=True)

        trace('ground_truth:start')
        gt_dict, fake_voxel_coors = self.get_ground_truth(
            batch_size, device, low_level_point_feature, point_coors, voxel_coors, voxel_feats
        )
        trace('ground_truth:done')

        trace('mask_voxels:start')
        voxel_info_decoder, voxel_info_encoder = self.mask_voxels(
            device,
            voxel_coors,
            voxel_feats,
            fake_voxel_coors,
            point_coors=point_coors,
            point_sem_labels=point_sem_labels,
            point_sem_valid_mask=point_sem_valid_mask,
            sample_idx=sample_idx
        )
        trace('mask_voxels:done')

        voxel_info_decoder["gt_dict"] = gt_dict
        voxel_info_encoder["voxel_info_decoder"] = voxel_info_decoder

        return voxel_info_encoder

    # -------------------------------------------------------------------------
    # Helpers for semantic / priority masking
    # -------------------------------------------------------------------------
    def _ensure_point_sem_labels(self, point_sem_labels, point_coors):
        if point_sem_labels is None:
            raise ValueError(
                "semantic_masking=True but point_sem_labels is None. "
                "Please pass point_sem_labels through the data pipeline and model call path."
            )

        if not torch.is_tensor(point_sem_labels):
            point_sem_labels = torch.as_tensor(
                point_sem_labels, device=point_coors.device, dtype=torch.long
            )
        else:
            point_sem_labels = point_sem_labels.to(point_coors.device).long()

        if len(point_sem_labels) != len(point_coors):
            raise ValueError(
                "Mismatch between point_sem_labels and point_coors: "
                f"{len(point_sem_labels)} labels vs {len(point_coors)} point coordinates."
            )
        return point_sem_labels

    # ========================= ADDED FOR MULTI-SWEEP SEMANTIC COMPATIBILITY =========================
    def _ensure_point_sem_valid_mask(self, point_sem_valid_mask, point_coors, point_sem_labels=None):
        """
        Return a boolean mask aligned with point_coors:
            True  -> point has a valid semantic label (usually keyframe point)
            False -> point is unlabeled / ignore (usually sweep-only point)

        Backward-compatible fallback:
            if point_sem_valid_mask is None, infer validity from point_sem_labels >= 0.
        """
        if point_sem_valid_mask is None:
            if point_sem_labels is None:
                return torch.ones(len(point_coors), device=point_coors.device, dtype=torch.bool)
            return point_sem_labels >= 0

        if not torch.is_tensor(point_sem_valid_mask):
            point_sem_valid_mask = torch.as_tensor(
                point_sem_valid_mask, device=point_coors.device, dtype=torch.bool
            )
        else:
            point_sem_valid_mask = point_sem_valid_mask.to(point_coors.device, dtype=torch.bool)

        if len(point_sem_valid_mask) != len(point_coors):
            raise ValueError(
                "Mismatch between point_sem_valid_mask and point_coors: "
                f"{len(point_sem_valid_mask)} mask entries vs {len(point_coors)} point coordinates."
            )
        return point_sem_valid_mask
    # ================================================================================================

    def _labels_match_any(self, labels, id_list):
        mask = torch.zeros_like(labels, dtype=torch.bool)
        if id_list is None or len(id_list) == 0:
            return mask
        for cls_id in id_list:
            mask |= (labels == int(cls_id))
        return mask

    def _build_semantic_target_voxel_mask(self, voxel_coors, point_coors, point_sem_labels, point_sem_valid_mask=None):
        """
        Backward-compatible single-class masking:
        a voxel is selected if it contains at least target_class_threshold valid points
        whose semantic label equals target_class_id.
        """
        point_sem_labels = self._ensure_point_sem_labels(point_sem_labels, point_coors)
        point_sem_valid_mask = self._ensure_point_sem_valid_mask(
            point_sem_valid_mask, point_coors, point_sem_labels
        )

        if self.target_class_id is None:
            raise ValueError(
                "semantic_masking=True but target_class_id is None. "
                "Please set target_class_id in the config."
            )

        point_indices = self.get_voxel_indices(point_coors)
        voxel_indices = self.get_voxel_indices(voxel_coors)

        is_target_point = point_sem_valid_mask & (point_sem_labels == int(self.target_class_id))
        n_target_points = int(is_target_point.sum().item())

        if n_target_points == 0:
            target_voxel_mask = torch.zeros(
                len(voxel_coors), device=voxel_coors.device, dtype=torch.bool
            )
            return target_voxel_mask, n_target_points

        max_index = int(torch.max(torch.cat([point_indices, voxel_indices])).item()) + 1
        target_counts_all = torch.bincount(
            point_indices[is_target_point], minlength=max_index
        )
        target_counts_per_voxel = target_counts_all[voxel_indices]

        target_voxel_mask = target_counts_per_voxel >= int(self.target_class_threshold)
        return target_voxel_mask, n_target_points

    def _build_priority_voxel_groups(self, voxel_coors, point_coors, point_sem_labels, point_sem_valid_mask=None):
        """
        Build voxel group masks using the priority groups.

        Priority assignment rule for mixed voxels:
            High > Medium > Low > Background
        i.e. if a voxel contains any high-priority valid point, it is treated as High.

        Sweep-only unlabeled points are ignored for semantic voting here and therefore
        naturally fall back to background if a voxel contains no valid semantic points.
        """
        point_sem_labels = self._ensure_point_sem_labels(point_sem_labels, point_coors)
        point_sem_valid_mask = self._ensure_point_sem_valid_mask(
            point_sem_valid_mask, point_coors, point_sem_labels
        )

        point_indices = self.get_voxel_indices(point_coors)
        voxel_indices = self.get_voxel_indices(voxel_coors)

        max_index = int(torch.max(torch.cat([point_indices, voxel_indices])).item()) + 1

        is_high_point = point_sem_valid_mask & self._labels_match_any(point_sem_labels, self.high_priority_ids)
        is_medium_point = point_sem_valid_mask & self._labels_match_any(point_sem_labels, self.medium_priority_ids)
        is_low_point = point_sem_valid_mask & self._labels_match_any(point_sem_labels, self.low_priority_ids)

        high_counts_all = torch.bincount(point_indices[is_high_point], minlength=max_index)
        medium_counts_all = torch.bincount(point_indices[is_medium_point], minlength=max_index)
        low_counts_all = torch.bincount(point_indices[is_low_point], minlength=max_index)

        high_counts_per_voxel = high_counts_all[voxel_indices]
        medium_counts_per_voxel = medium_counts_all[voxel_indices]
        low_counts_per_voxel = low_counts_all[voxel_indices]

        high_voxel_mask = high_counts_per_voxel > 0
        medium_voxel_mask = (~high_voxel_mask) & (medium_counts_per_voxel > 0)
        low_voxel_mask = (~high_voxel_mask) & (~medium_voxel_mask) & (low_counts_per_voxel > 0)

        # Any voxel not assigned to high/medium/low is treated as background.
        background_voxel_mask = ~(high_voxel_mask | medium_voxel_mask | low_voxel_mask)

        info = {
            "high_voxel_mask": high_voxel_mask,
            "medium_voxel_mask": medium_voxel_mask,
            "low_voxel_mask": low_voxel_mask,
            "background_voxel_mask": background_voxel_mask,
            "n_high_voxels": int(high_voxel_mask.sum().item()),
            "n_medium_voxels": int(medium_voxel_mask.sum().item()),
            "n_low_voxels": int(low_voxel_mask.sum().item()),
            "n_background_voxels": int(background_voxel_mask.sum().item()),
        }
        return info

    def _allocate_group_mask_counts(self, group_counts, group_weights, n_goal_masked):
        """
        Allocate an exact masked count per group so that:
          - total masked voxels = n_goal_masked exactly
          - groups with higher weight receive a larger share of the masking budget
          - no group is assigned more masks than its size

        group_counts:  [4] long tensor
        group_weights: [4] float tensor
        """
        total_voxels = int(group_counts.sum().item())
        n_goal_masked = int(max(0, min(n_goal_masked, total_voxels)))

        if n_goal_masked == 0:
            return torch.zeros_like(group_counts)
        if n_goal_masked == total_voxels:
            return group_counts.clone()

        scores = group_counts.float() * group_weights.float()
        if float(scores.sum().item()) <= 0:
            scores = group_counts.float()

        ideal = float(n_goal_masked) * scores / scores.sum()

        quotas = torch.floor(ideal).long()
        quotas = torch.minimum(quotas, group_counts)

        remaining = int(n_goal_masked - quotas.sum().item())
        deficits = ideal - quotas.float()

        # Greedily distribute leftover masks to the groups that are most under
        # their ideal quota, while respecting capacity.
        while remaining > 0:
            valid = quotas < group_counts
            if not bool(valid.any()):
                break

            valid_deficits = deficits.clone()
            valid_deficits[~valid] = -1e18

            best_idx = int(torch.argmax(valid_deficits).item())
            quotas[best_idx] += 1
            deficits[best_idx] = ideal[best_idx] - float(quotas[best_idx].item())
            remaining -= 1

        return quotas

    def _sample_groupwise_quota_mask(self, priority_info, n_goal_masked, device):
        """
        Exact group-wise quota masking:
          1) compute exact masked quota per group from group sizes and weights
          2) sample uniformly at random within each group
        """
        high_mask = priority_info["high_voxel_mask"]
        medium_mask = priority_info["medium_voxel_mask"]
        low_mask = priority_info["low_voxel_mask"]
        background_mask = priority_info["background_voxel_mask"]

        group_masks = [high_mask, medium_mask, low_mask, background_mask]
        group_counts = torch.tensor(
            [
                priority_info["n_high_voxels"],
                priority_info["n_medium_voxels"],
                priority_info["n_low_voxels"],
                priority_info["n_background_voxels"],
            ],
            device=device,
            dtype=torch.long
        )
        group_weights = torch.tensor(
            [
                self.high_priority_weight,
                self.medium_priority_weight,
                self.low_priority_weight,
                self.background_weight,
            ],
            device=device,
            dtype=torch.float32
        )

        quotas = self._allocate_group_mask_counts(group_counts, group_weights, n_goal_masked)

        total_voxels = int(group_counts.sum().item())
        mask = torch.zeros(total_voxels, device=device, dtype=torch.bool)

        masked_high = masked_medium = masked_low = masked_background = 0

        for group_id, (group_mask, quota) in enumerate(zip(group_masks, quotas.tolist())):
            if quota <= 0:
                continue

            group_idx = group_mask.nonzero(as_tuple=False).view(-1)
            if len(group_idx) == 0:
                continue

            quota = min(int(quota), len(group_idx))
            perm = torch.randperm(len(group_idx), device=device)
            selected_idx = group_idx[perm[:quota]]
            mask[selected_idx] = True

            if group_id == 0:
                masked_high = quota
            elif group_id == 1:
                masked_medium = quota
            elif group_id == 2:
                masked_low = quota
            else:
                masked_background = quota

        quota_info = {
            "target_high_masked": int(quotas[0].item()),
            "target_medium_masked": int(quotas[1].item()),
            "target_low_masked": int(quotas[2].item()),
            "target_background_masked": int(quotas[3].item()),
            "masked_high": masked_high,
            "masked_medium": masked_medium,
            "masked_low": masked_low,
            "masked_background": masked_background,
        }
        return mask, quota_info

    def mask_voxels(self, device, voxel_coors, voxel_feats, fake_voxel_coors,
                    point_coors=None, point_sem_labels=None, point_sem_valid_mask=None, sample_idx=None):
        """
        Masking logic:
          1) priority-based exact group-wise quota masking
          2) backward-compatible target-class masking
          3) fallback random masking
        """
        if self.semantic_masking and self.priority_masking:
            priority_info = self._build_priority_voxel_groups(
                voxel_coors=voxel_coors,
                point_coors=point_coors,
                point_sem_labels=point_sem_labels,
                point_sem_valid_mask=point_sem_valid_mask,
            )

            n_total_voxels = len(voxel_feats)
            n_goal_masked = int(round(float(self.target_total_mask_ratio) * n_total_voxels))

            mask, quota_info = self._sample_groupwise_quota_mask(
                priority_info=priority_info,
                n_goal_masked=n_goal_masked,
                device=device,
            )

            if self.debug_semantic_masking and self._debug_print_count < self.debug_print_limit:
                n_masked_now = int(mask.sum().item())
                final_masked_pct = 100.0 * float(n_masked_now) / max(n_total_voxels, 1)

                masked_high = quota_info["masked_high"]
                masked_medium = quota_info["masked_medium"]
                masked_low = quota_info["masked_low"]
                masked_background = quota_info["masked_background"]

                high_total = max(priority_info["n_high_voxels"], 1)
                medium_total = max(priority_info["n_medium_voxels"], 1)
                low_total = max(priority_info["n_low_voxels"], 1)
                background_total = max(priority_info["n_background_voxels"], 1)

                masked_high_pct = 100.0 * float(masked_high) / float(high_total)
                masked_medium_pct = 100.0 * float(masked_medium) / float(medium_total)
                masked_low_pct = 100.0 * float(masked_low) / float(low_total)
                masked_background_pct = 100.0 * float(masked_background) / float(background_total)

                print(
                    "[priority-mask-debug] "
                    f"sample_idx={sample_idx} "
                    f"occupied_voxels={n_total_voxels} "
                    f"goal_masked_voxels={n_goal_masked} "
                    f"final_masked_voxels={n_masked_now} "
                    f"final_masked_pct={final_masked_pct:.6f}% "
                    f"high_voxels={priority_info['n_high_voxels']} "
                    f"medium_voxels={priority_info['n_medium_voxels']} "
                    f"low_voxels={priority_info['n_low_voxels']} "
                    f"background_voxels={priority_info['n_background_voxels']} "
                    f"weights=(high={self.high_priority_weight}, "
                    f"medium={self.medium_priority_weight}, "
                    f"low={self.low_priority_weight}, "
                    f"background={self.background_weight})",
                    flush=True
                )

                print(
                    "[priority-mask-debug-targets] "
                    f"sample_idx={sample_idx} "
                    f"target_high_masked={quota_info['target_high_masked']} "
                    f"target_medium_masked={quota_info['target_medium_masked']} "
                    f"target_low_masked={quota_info['target_low_masked']} "
                    f"target_background_masked={quota_info['target_background_masked']}",
                    flush=True
                )

                print(
                    "[priority-mask-debug-groups] "
                    f"sample_idx={sample_idx} "
                    f"masked_high={masked_high}/{priority_info['n_high_voxels']} ({masked_high_pct:.2f}%) "
                    f"masked_medium={masked_medium}/{priority_info['n_medium_voxels']} ({masked_medium_pct:.2f}%) "
                    f"masked_low={masked_low}/{priority_info['n_low_voxels']} ({masked_low_pct:.2f}%) "
                    f"masked_background={masked_background}/{priority_info['n_background_voxels']} ({masked_background_pct:.2f}%)",
                    flush=True
                )

                self._debug_print_count += 1

        elif self.semantic_masking:
            # Backward-compatible single-class logic
            target_voxel_mask, n_target_points = self._build_semantic_target_voxel_mask(
                voxel_coors=voxel_coors,
                point_coors=point_coors,
                point_sem_labels=point_sem_labels,
                point_sem_valid_mask=point_sem_valid_mask,
            )

            n_total_voxels = len(voxel_feats)
            n_goal_masked = int(round(float(self.target_total_mask_ratio) * n_total_voxels))
            n_target_voxels = int(target_voxel_mask.sum().item())

            n_random_rest = max(0, n_goal_masked - n_target_voxels)
            non_target_idx = (~target_voxel_mask).nonzero().ravel()
            n_random_rest = min(n_random_rest, len(non_target_idx))

            random_rest_mask = torch.zeros(
                len(voxel_feats), device=device, dtype=torch.bool
            )
            if n_random_rest > 0:
                perm = torch.randperm(len(non_target_idx), device=device)
                random_rest_idx = non_target_idx[perm[:n_random_rest]]
                random_rest_mask[random_rest_idx] = True

            mask = target_voxel_mask | random_rest_mask

            if self.debug_semantic_masking and self._debug_print_count < self.debug_print_limit:
                target_voxel_pct = 100.0 * float(n_target_voxels) / max(n_total_voxels, 1)
                random_rest_pct = 100.0 * float(n_random_rest) / max(n_total_voxels, 1)
                n_masked_now = int(mask.sum().item())
                final_masked_pct = 100.0 * float(n_masked_now) / max(n_total_voxels, 1)

                print(
                    "[semantic-mask-debug] "
                    f"sample_idx={sample_idx} "
                    f"class={self.target_class_name} "
                    f"class_id={self.target_class_id} "
                    f"thr={self.target_class_threshold} "
                    f"occupied_voxels={n_total_voxels} "
                    f"target_points={n_target_points} "
                    f"target_voxels={n_target_voxels} "
                    f"target_pct={target_voxel_pct:.6f}% "
                    f"random_rest_voxels={n_random_rest} "
                    f"random_rest_pct={random_rest_pct:.6f}% "
                    f"final_masked_voxels={n_masked_now} "
                    f"final_masked_pct={final_masked_pct:.6f}%",
                    flush=True
                )
                self._debug_print_count += 1

        else:
            # Original random masking behaviour
            mask = torch.rand(len(voxel_feats), device=device) < self.masking_ratio

        masked_idx, unmasked_idx = mask.nonzero().ravel(), (~mask).nonzero().ravel()
        n_masked_voxels, n_unmasked_voxels = len(masked_idx), len(unmasked_idx)

        # Add fake voxels
        if self.use_fake_voxels:
            fake_voxel_idx = torch.arange(len(fake_voxel_coors), device=device) + len(voxel_coors)
            voxel_coors = torch.cat([voxel_coors, fake_voxel_coors], dim=0)
            fake_voxel_feats = torch.zeros(
                (len(fake_voxel_coors), voxel_feats.shape[1]),
                device=device,
                dtype=voxel_feats.dtype
            )
            voxel_feats = torch.cat([voxel_feats, fake_voxel_feats], dim=0)
            mask = torch.cat([mask, torch.zeros(len(fake_voxel_coors), device=device, dtype=torch.bool)])
            n_fake_voxels = len(fake_voxel_idx)

        # Get info for decoder input
        voxel_info_decoder = super().forward(voxel_feats, voxel_coors, batch_size=None)
        assert len(voxel_info_decoder["voxel_feats"]) == len(voxel_feats), \
            "Dropping is not allowed for reconstruction"

        unmasked_voxels = voxel_feats[unmasked_idx]
        unmasked_voxel_coors = voxel_coors[unmasked_idx]

        if self.masked_window_shape is not None:
            assert self.unmasked_window_shape is not None, "Cannot restore the window shape"
            self.window_shape = self.masked_window_shape

        # Get info for encoder input
        voxel_info_encoder = super().forward(unmasked_voxels, unmasked_voxel_coors, batch_size=None)
        assert len(voxel_info_encoder["voxel_feats"]) == n_unmasked_voxels, \
            "Dropping is not allowed for reconstruction"

        if self.masked_window_shape:
            self.window_shape = self.unmasked_window_shape

        voxel_info_decoder["mask"] = mask
        voxel_info_decoder["n_unmasked"] = n_unmasked_voxels
        voxel_info_decoder["n_masked"] = n_masked_voxels
        voxel_info_decoder["unmasked_idx"] = unmasked_idx
        voxel_info_decoder["masked_idx"] = masked_idx

        if self.use_fake_voxels:
            voxel_info_decoder["fake_voxel_idx"] = fake_voxel_idx
            voxel_info_decoder["n_fake"] = n_fake_voxels

        # Index mapping from decoder output to other
        dec2dec_input_idx = torch.argsort(voxel_info_decoder["original_index"])
        dec2masked_idx = dec2dec_input_idx[masked_idx]
        dec2unmasked_idx = dec2dec_input_idx[unmasked_idx]
        dec2enc_idx = dec2unmasked_idx[voxel_info_encoder["original_index"]]

        voxel_info_decoder["dec2input_idx"] = dec2dec_input_idx
        voxel_info_decoder["dec2unmasked_idx"] = dec2unmasked_idx
        voxel_info_decoder["dec2masked_idx"] = dec2masked_idx
        voxel_info_decoder["dec2enc_idx"] = dec2enc_idx

        if self.use_fake_voxels:
            dec2fake_idx = dec2dec_input_idx[fake_voxel_idx]
            voxel_info_decoder["dec2fake_idx"] = dec2fake_idx

        # Debug - sanity check
        if self.debug:
            decoder_feats = voxel_info_decoder["voxel_feats"]
            decoder_coors = voxel_info_decoder["voxel_coors"]

            encoder_feats = voxel_info_encoder["voxel_feats"]
            encoder_coors = voxel_info_encoder["voxel_coors"]

            assert torch.allclose(decoder_feats[dec2dec_input_idx], voxel_feats), \
                "The mapping from decoder to decoder input is invalid"
            assert torch.allclose(decoder_coors[dec2dec_input_idx], voxel_coors.long()), \
                "The mapping from decoder to decoder input is invalid"

            assert torch.allclose(decoder_feats[dec2masked_idx], voxel_feats[masked_idx]), \
                "The mapping from decoder to masked input is invalid"
            assert torch.allclose(decoder_coors[dec2masked_idx], voxel_coors[masked_idx].long()), \
                "The mapping from decoder to masked input is invalid"

            assert torch.allclose(decoder_feats[dec2unmasked_idx], unmasked_voxels), \
                "The mapping from decoder to encoder input is invalid"
            assert torch.allclose(decoder_coors[dec2unmasked_idx], unmasked_voxel_coors.long()), \
                "The mapping from decoder to encoder input is invalid"

            assert torch.allclose(decoder_feats[dec2enc_idx], encoder_feats), \
                "The mapping from decoder to encoder output is invalid"
            assert torch.allclose(decoder_coors[dec2enc_idx], encoder_coors.long()), \
                "The mapping from decoder to encoder output is invalid"

            if self.use_fake_voxels:
                assert (decoder_feats[dec2fake_idx] == 0).all(), \
                    "The mapping from decoder to fake voxels is invalid"
                assert torch.allclose(decoder_coors[dec2fake_idx], fake_voxel_coors.long()), \
                    "The mapping from decoder to fake voxels is invalid"

        return voxel_info_decoder, voxel_info_encoder

    def get_ground_truth(self, batch_size, device, low_level_point_feature, point_coors, voxel_coors, voxel_feats):
        gt_dict = {}
        vx, vy, vz = self.sparse_shape
        max_num_voxels = batch_size * vx * vy * vz

        point_indices = self.get_voxel_indices(point_coors)
        voxel_indices = self.get_voxel_indices(voxel_coors)

        # Points per voxel
        if self.use_num_points:
            n_points_per_voxel_with_zeros = torch.bincount(point_indices)
            point_indices_unique = n_points_per_voxel_with_zeros.nonzero().ravel()
            n_points_per_voxel = n_points_per_voxel_with_zeros[voxel_indices]
            gt_dict["num_points_per_voxel"] = n_points_per_voxel

            assert (n_points_per_voxel > 0).all(), "Exists voxel without connected points"
            assert len(point_indices_unique) == len(voxel_indices), \
                "There is a mismatch between point indices and voxel indices"
            assert (point_indices_unique == voxel_indices.sort()[0]).all(), \
                "There is a mismatch between point indices and voxel indices"

        # Get points per voxel
        if self.use_chamfer:
            points_rel_center = low_level_point_feature[:, -3:]
            assert self.pred_dims in [2, 3], "Either use x and y or x, y, and z"
            points_rel_center = points_rel_center[:, :self.pred_dims].clone()

            pointr_rel_norm = 2 / torch.tensor(self.voxel_size, device=device).view(1, -1)
            points_rel_center = points_rel_center * pointr_rel_norm  # x,y,z all in range [-1, 1]

            shuffle = torch.argsort(torch.rand(len(point_indices), device=device))  # Shuffle to drop random points
            restore = torch.argsort(shuffle)
            inner_voxel_inds = get_inner_win_inds(point_indices[shuffle])[restore]
            drop_mask = inner_voxel_inds < self.drop_points_th

            points_rel_center = points_rel_center[drop_mask]
            inner_voxel_inds = inner_voxel_inds[drop_mask].long()
            dropped_point_indices = point_indices[drop_mask].long()

            gt_points = torch.zeros(
                (max_num_voxels, self.drop_points_th, 3),
                device=device,
                dtype=points_rel_center.dtype
            )
            gt_points_padding = torch.ones(
                (max_num_voxels, self.drop_points_th),
                device=device,
                dtype=torch.long
            )

            gt_points[dropped_point_indices, inner_voxel_inds] = points_rel_center
            gt_points_padding[dropped_point_indices, inner_voxel_inds] = 0  # not_padded -> 0, padded -> 1

            gt_dict["points_per_voxel"] = gt_points[voxel_indices]
            gt_dict["points_per_voxel_padding"] = gt_points_padding[voxel_indices]
            gt_dict["gt_points"] = low_level_point_feature[:, :self.pred_dims]  # For visualization
            gt_dict["gt_point_coors"] = point_coors  # For visualization

            assert len(gt_dict["points_per_voxel"]) == len(voxel_feats), \
                "Wrong number of point collections"

        if self.use_chamfer and self.use_num_points:
            test_mask = n_points_per_voxel < self.drop_points_th
            _n_points_per_voxel = (1 - gt_dict["points_per_voxel_padding"]).sum(1)

            assert (_n_points_per_voxel[test_mask] == n_points_per_voxel[test_mask]).all(), \
                "Mismatch between counted points per voxel and found points per voxel"
            assert (_n_points_per_voxel[~test_mask] == self.drop_points_th).all(), \
                "Error when dropping points for voxels with too many points"

        fake_voxel_coors = None
        if self.use_fake_voxels:
            max_num_voxels_per_batch = vx * vy * vz
            voxels_per_batch = torch.bincount(voxel_coors[:, 0].long())
            n_fake_voxels_per_batch = (voxels_per_batch * self.fake_voxel_ratio).long()
            n_fake_voxels = int(n_fake_voxels_per_batch.sum())

            occupied = torch.zeros(max_num_voxels, device=device, dtype=torch.bool)
            occupied[voxel_indices] = True
            occupied = occupied.view(batch_size, -1)

            fake_voxel_idxs = [
                torch.where(~occupied[b])[0] + (b * max_num_voxels_per_batch)
                for b in range(batch_size)
            ]
            fake_voxel_idxs = torch.cat([
                idx[torch.randperm(len(idx), device=device)][:n_fake]
                for idx, n_fake in zip(fake_voxel_idxs, n_fake_voxels_per_batch)
            ])

            fake_voxel_coors = torch.zeros(
                (n_fake_voxels, voxel_coors.shape[1]),
                device=device,
                dtype=voxel_coors.dtype
            )
            fake_voxel_coors[:, 0] = fake_voxel_idxs // (vz * vy * vx)                 # batch index
            fake_voxel_coors[:, 1] = (fake_voxel_idxs % (vz * vy * vx)) // (vy * vx)   # z index
            fake_voxel_coors[:, 2] = (fake_voxel_idxs % (vy * vx)) // vx               # y index
            fake_voxel_coors[:, 3] = fake_voxel_idxs % vx                               # x index

            mask = torch.zeros((len(voxel_coors) + len(fake_voxel_coors)), device=device, dtype=torch.float)
            mask[len(voxel_coors):] = 1.
            gt_dict["fake_voxel_mask"] = mask

        return gt_dict, fake_voxel_coors

    def get_voxel_indices(self, coors):
        vx, vy, vz = self.sparse_shape
        indices = (
            coors[:, 0] * vz * vy * vx +   # batch
            coors[:, 1] * vy * vx +        # z
            coors[:, 2] * vx +             # y
            coors[:, 3]                    # x
        ).long()
        return indices
