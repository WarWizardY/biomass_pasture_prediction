"""
Loss function that includes NDVI and Height auxiliary tasks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BiomassLossWithMetadata(nn.Module):
    """
    Loss that includes:
    1. Main biomass loss (weighted by competition weights)
    2. NDVI auxiliary loss
    3. Height auxiliary loss
    """
    
    def __init__(self, ndvi_weight=0.1, height_weight=0.1):
        super().__init__()
        self.ndvi_weight = ndvi_weight
        self.height_weight = height_weight
    
    def forward(self, preds, targets):
        # Reconstruct biomass components
        total = torch.expm1(preds["log_total"]).clamp(min=0)
        
        green  = preds["frac_green"]  * total
        dead   = preds["frac_dead"]   * total
        clover = preds["frac_clover"] * total
        gdm    = preds["frac_gdm"]    * total
        
        # Main biomass loss (competition weights)
        loss = 0.0
        
        # Dry_Total_g: weight 0.5
        loss += 0.5 * F.mse_loss(
            preds["log_total"],
            torch.log1p(targets["Dry_Total_g"])
        )
        loss += 0.5 * F.mse_loss(total, targets["Dry_Total_g"])
        
        # GDM_g: weight 0.2
        loss += 0.2 * F.mse_loss(gdm, targets["GDM_g"])
        
        # Others: weight 0.1 each
        loss += 0.1 * F.mse_loss(green, targets["Dry_Green_g"])
        loss += 0.1 * F.mse_loss(dead, targets["Dry_Dead_g"])
        loss += 0.1 * F.mse_loss(clover, targets["Dry_Clover_g"])
        
        # Physics consistency
        loss += 0.3 * F.l1_loss(green + dead + clover, total)
        loss += 0.3 * F.l1_loss(gdm, green + clover)
        
        # Auxiliary losses (if targets available)
        if "Pre_GSHH_NDVI" in targets:
            ndvi_loss = F.mse_loss(preds["ndvi"], targets["Pre_GSHH_NDVI"])
            loss += self.ndvi_weight * ndvi_loss
        
        if "Height_Ave_cm" in targets:
            height_loss = F.mse_loss(preds["height"], targets["Height_Ave_cm"])
            loss += self.height_weight * height_loss
        
        return loss

