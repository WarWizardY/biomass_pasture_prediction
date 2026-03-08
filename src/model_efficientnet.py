import torch
import torch.nn as nn
import timm


class BiomassModel(nn.Module):
    """
    EfficientNet-B3 regression model
    """

    def __init__(self, backbone_name="efficientnet_b3"):
        super().__init__()

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )

        feat_dim = self.backbone.num_features
        self.head = nn.Linear(feat_dim, 5)

    def forward(self, x):
        feats = self.backbone(x)
        out = self.head(feats)

        return {
            "Dry_Green_g": out[:, 0],
            "Dry_Dead_g": out[:, 1],
            "Dry_Clover_g": out[:, 2],
            "GDM_g": out[:, 3],
            "Dry_Total_g": out[:, 4],
        }
