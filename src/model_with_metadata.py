"""
Simple biomass prediction model matching saved checkpoint architecture.
Outputs 5 biomass components directly.
"""
import torch
import torch.nn as nn
import timm


class BiomassModelWithMetadata(nn.Module):
    """
    Simple model that predicts 5 biomass components.
    Matches the architecture of saved model checkpoints.
    """
    
    def __init__(self, backbone_name="efficientnet_b4"):
        super().__init__()
        
        # Backbone
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=0
        )
        feat_dim = self.backbone.num_features
        
        # Simple head matching checkpoint architecture
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 5)  # 5 biomass outputs
        )
        
        self.LOG_TOTAL_OFFSET = 3.0
    
    def forward(self, x):
        # Extract features from backbone
        feats = self.backbone(x)
        
        # Pass through head
        raw_output = self.head(feats)
        
        # Apply transformations to match target ranges
        outputs = {
            "log_total": raw_output[:, 0] + self.LOG_TOTAL_OFFSET,
            "frac_green": torch.sigmoid(raw_output[:, 1]),
            "frac_dead": torch.sigmoid(raw_output[:, 2]),
            "frac_clover": torch.sigmoid(raw_output[:, 3]),
            "frac_gdm": torch.sigmoid(raw_output[:, 4]),
        }
        
        return outputs

