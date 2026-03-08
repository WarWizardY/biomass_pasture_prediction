import torch
import torch.nn as nn
import timm


class BiomassModel(nn.Module):
    """
    ConvNeXt-Base (Facebook IN22k → IN1k pretrained),
    collapse-proof, physics-aware.
    """

    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k",
            pretrained=True,
            num_classes=0
        )

        feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 5)
        )

        # Prevent log_total collapse
        self.LOG_TOTAL_OFFSET = 3.0

    def forward(self, x):
        feats = self.backbone(x)
        out = self.head(feats)

        return {
            "log_total": out[:, 0] + self.LOG_TOTAL_OFFSET,
            "frac_green": torch.sigmoid(out[:, 1]),
            "frac_dead": torch.sigmoid(out[:, 2]),
            "frac_clover": torch.sigmoid(out[:, 3]),
            "frac_gdm": torch.sigmoid(out[:, 4]),
        }
