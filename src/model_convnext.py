import torch
import torch.nn as nn
import timm


class BiomassModel(nn.Module):
    """
    Collapse-proof biomass model.

    Outputs:
    - log_total (with floor offset)
    - component fractions in (0, 1)
    """

    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_tiny.in12k_ft_in1k",
            pretrained=True,
            num_classes=0
        )

        feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 5)
        )

        # log_total floor (prevents zero-collapse)
        self.LOG_TOTAL_OFFSET = 3.0   # expm1(3) ≈ 19

    def forward(self, x):
        feats = self.backbone(x)
        out = self.head(feats)

        return {
            # log_total is now anchored away from 0
            "log_total": out[:, 0] + self.LOG_TOTAL_OFFSET,

            # fractions remain bounded
            "frac_green": torch.sigmoid(out[:, 1]),
            "frac_dead": torch.sigmoid(out[:, 2]),
            "frac_clover": torch.sigmoid(out[:, 3]),
            "frac_gdm": torch.sigmoid(out[:, 4]),
        }
