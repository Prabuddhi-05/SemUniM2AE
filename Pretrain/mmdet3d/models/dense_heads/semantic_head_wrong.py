import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.models import HEADS


@HEADS.register_module()
class VoxelSemanticHead(nn.Module):
    """Voxel semantic head for UniM2AE pretraining.

    This head consumes the fused LiDAR decoder features from UniM2AE and
    predicts per-voxel semantic logits.

    Expected GT fields in gt_dict:
        - voxel_sem_labels: [N_voxels] long
        - voxel_sem_valid_mask: [N_voxels] bool

    By default, semantics are predicted for masked voxels only.
    """

    def __init__(self,
                 in_channels=192,
                 feat_channels=192,
                 num_classes=32,
                 ignore_index=-1,
                 only_masked=True,
                 loss_weight=1.0):
        super().__init__()
        self.in_channels = int(in_channels)
        self.feat_channels = int(feat_channels)
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.only_masked = bool(only_masked)
        self.loss_weight = float(loss_weight)

        self.classifier = nn.Sequential(
            nn.Linear(self.in_channels, self.feat_channels),
            nn.ReLU(inplace=True),
            nn.Linear(self.feat_channels, self.num_classes),
        )

    def _get_decoder_container(self, x):
        """Handle both possible input layouts."""
        if "voxel_info_decoder" in x:
            voxel_info = x["voxel_info_decoder"]
            gt_dict = voxel_info["gt_dict"]
        else:
            voxel_info = x
            gt_dict = x["gt_dict"]
        return voxel_info, gt_dict

    def forward(self, x, show=False):
        """Forward semantic prediction.

        Args:
            x (dict): UniM2AE LiDAR decoder dict.
            show (bool): kept only for interface compatibility.

        Returns:
            tuple(dict,): prediction dict wrapped in a tuple, matching the
            style used by ReconstructionHead.
        """
        voxel_info, gt_dict = self._get_decoder_container(x)

        # IMPORTANT:
        # Use the fused decoder output written in unim2ae.py:
        #   lidar_x[0]['output'] = lidar_proj_feat
        #
        # This is the 192-d feature that matches the config.
        decoder_voxel_feats = x["output"]

        if decoder_voxel_feats.dim() != 2:
            raise ValueError(
                f"Expected x['output'] to be a 2D tensor [N_voxels, C], "
                f"but got shape {tuple(decoder_voxel_feats.shape)}"
            )

        pred_dict = {
            "voxel_coors": voxel_info["voxel_coors"],
        }

        if self.only_masked:
            masked_dec_idx = voxel_info["dec2masked_idx"]
            masked_input_idx = voxel_info["masked_idx"]

            masked_feats = decoder_voxel_feats[masked_dec_idx]
            pred_logits_masked = self.classifier(masked_feats)

            pred_dict["pred_sem_logits_masked"] = pred_logits_masked
            pred_dict["gt_sem_labels_masked"] = gt_dict["voxel_sem_labels"][masked_input_idx]
            pred_dict["gt_sem_valid_masked"] = gt_dict["voxel_sem_valid_mask"][masked_input_idx]
        else:
            real_voxel_count = len(gt_dict["voxel_sem_labels"])
            dec2input_idx = voxel_info["dec2input_idx"]

            # First real_voxel_count entries in input order correspond to real
            # occupied voxels. Fake voxels, if present, are appended after them.
            real_dec_idx = dec2input_idx[:real_voxel_count]
            real_feats = decoder_voxel_feats[real_dec_idx]
            pred_logits = self.classifier(real_feats)

            pred_dict["pred_sem_logits"] = pred_logits
            pred_dict["gt_sem_labels"] = gt_dict["voxel_sem_labels"]
            pred_dict["gt_sem_valid_mask"] = gt_dict["voxel_sem_valid_mask"]

        return (pred_dict,)

    def _semantic_ce_loss(self, pred_logits, gt_labels, gt_valid_mask):
        """Cross-entropy loss over valid voxel semantic targets only."""
        if pred_logits.numel() == 0:
            return pred_logits.sum() * 0.0

        if gt_valid_mask is None:
            valid_mask = gt_labels != self.ignore_index
        else:
            valid_mask = gt_valid_mask.bool() & (gt_labels != self.ignore_index)

        if not bool(valid_mask.any()):
            return pred_logits.sum() * 0.0

        pred_logits = pred_logits[valid_mask]
        gt_labels = gt_labels[valid_mask].long()

        return F.cross_entropy(
            pred_logits,
            gt_labels,
            ignore_index=self.ignore_index,
            reduction='mean'
        )

    def loss(self, pred_dict, **kwargs):
        """Compute semantic loss."""
        loss_dict = {}

        if "pred_sem_logits_masked" in pred_dict:
            loss_sem_masked = self._semantic_ce_loss(
                pred_logits=pred_dict["pred_sem_logits_masked"],
                gt_labels=pred_dict["gt_sem_labels_masked"],
                gt_valid_mask=pred_dict["gt_sem_valid_masked"],
            )
            loss_dict["loss_sem_masked"] = loss_sem_masked * self.loss_weight

        if "pred_sem_logits" in pred_dict:
            loss_sem = self._semantic_ce_loss(
                pred_logits=pred_dict["pred_sem_logits"],
                gt_labels=pred_dict["gt_sem_labels"],
                gt_valid_mask=pred_dict["gt_sem_valid_mask"],
            )
            loss_dict["loss_sem"] = loss_sem * self.loss_weight

        return loss_dict
