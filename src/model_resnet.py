import torch
import torch.nn as nn
import timm


TARGETS = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g"
]


class BiomassModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "resnet50.a1_in1k",
            pretrained=True,
            num_classes=0
        )

        feat_dim = self.backbone.num_features

        self.heads = nn.ModuleDict({
            t: nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 1)
            )
            for t in TARGETS
        })

    def forward(self, x):
        feats = self.backbone(x)
        out = {}
        for t, head in self.heads.items():
            out[t] = head(feats).squeeze(1)
        return out
