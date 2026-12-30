import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.models import HEADS


@HEADS.register_module()
class PointSemanticHead(nn.Module):
    """Semantic segmentation head.

    Expected usage:
        - Input features are semantic features of shape [N, C_in]
        - For Method 1:
              [gathered post-MMIM feature, point offset]
        - For Method 2:
              [gathered decoder-side voxel feature, point offset]
              for point-wise semantic prediction on points belonging to
              both masked and unmasked real voxels
        - Output logits are [N, num_classes]
        - Semantic labels are raw nuScenes lidarseg class IDs
        - Ignore labels should use ignore_index = -1

    Args:
        in_channels (int): Input feature dimension.
        num_classes (int): Number of semantic classes.
        hidden_channels (int): Hidden layer width for the MLP.
        num_layers (int): Number of linear layers in the MLP.
        dropout (float): Dropout probability.
        ignore_index (int): Label to ignore in CE loss.
        loss_weight (float): Weight applied to semantic loss.
    """

    def __init__(self,
                 in_channels,
                 num_classes,
                 hidden_channels=128,
                 num_layers=2,
                 dropout=0.0,
                 ignore_index=-1,
                 loss_weight=1.0):
        super(PointSemanticHead, self).__init__()

        assert num_layers >= 1, "num_layers must be >= 1"

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.ignore_index = ignore_index
        self.loss_weight = loss_weight

        layers = []
        if num_layers == 1:
            layers.append(nn.Linear(in_channels, num_classes))
        else:
            layers.append(nn.Linear(in_channels, hidden_channels))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_channels, hidden_channels))
                layers.append(nn.ReLU(inplace=True))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))

            layers.append(nn.Linear(hidden_channels, num_classes))

        self.mlp = nn.Sequential(*layers)

    # ========================= NEW PART FOR METHOD 2: DECODER-SIDE POINT SEMANTIC BRANCH =========================
    # No functional change is required in this head for the point-wise
    # decoder-side Method 2.
    # It is already a generic MLP classifier that can take:
    #   [decoder-side voxel feature, point offset]
    # as input, as long as the config sets the correct in_channels = 128 + 3.
    # =============================================================================================================
    def forward(self, point_features):
        """Forward pass.

        Args:
            point_features (Tensor): [N, in_channels]
                - Method 1: point-wise semantic inputs from post-MMIM features
                - Method 2: point-wise semantic inputs from decoder-side
                  voxel features + point offsets

        Returns:
            Tensor: semantic logits [N, num_classes]
        """
        return self.mlp(point_features)

    def loss(self, pred_logits, target_labels, valid_mask=None):
        """Compute semantic CE loss.

        Args:
            pred_logits (Tensor): [N, num_classes]
            target_labels (Tensor): [N]
            valid_mask (Tensor, optional): [N] bool tensor.
                True for valid labeled entries, False otherwise.

        Returns:
            Tensor: scalar semantic loss
        """
        if target_labels.dtype != torch.long:
            target_labels = target_labels.long()

        if valid_mask is not None:
            valid_mask = valid_mask.bool().to(pred_logits.device)
            target_labels = target_labels.to(pred_logits.device)

            # Also enforce ignore_index filtering
            valid_mask = valid_mask & (target_labels != self.ignore_index)

            if valid_mask.sum() == 0:
                return pred_logits.sum() * 0.0

            pred_logits = pred_logits[valid_mask]
            target_labels = target_labels[valid_mask]
        else:
            target_labels = target_labels.to(pred_logits.device)

            non_ignore_mask = (target_labels != self.ignore_index)
            if non_ignore_mask.sum() == 0:
                return pred_logits.sum() * 0.0

            pred_logits = pred_logits[non_ignore_mask]
            target_labels = target_labels[non_ignore_mask]

        loss = F.cross_entropy(
            pred_logits,
            target_labels,
            ignore_index=self.ignore_index
        )

        return self.loss_weight * loss

    def predict(self, pred_logits):
        """Get predicted class IDs.

        Args:
            pred_logits (Tensor): [N, num_classes]

        Returns:
            Tensor: [N]
        """
        return torch.argmax(pred_logits, dim=1)
