import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# FUNCTION VERSION (BACKWARD COMPATIBLE)
# ============================================================
def biomass_loss(
    outputs,
    targets,
    weights,
    height_aux_weight=0.05,
    ndvi_aux_weight=0.02
):
    total_loss = 0.0
    loss_details = {}

    # ---- Main biomass loss (log-space) ----
    for key, w in weights.items():
        pred = torch.log1p(outputs[key])
        true = torch.log1p(targets[key])
        mse = F.mse_loss(pred, true)
        total_loss += w * mse
        loss_details[f"mse_{key}"] = mse.item()

    # ---- Optional Height aux ----
    if "Height" in outputs and "Height" in targets:
        height_loss = F.mse_loss(outputs["Height"], targets["Height"])
        total_loss += height_aux_weight * height_loss
        loss_details["aux_Height"] = height_loss.item()

    # ---- Optional NDVI aux ----
    if "NDVI" in outputs and "NDVI" in targets:
        ndvi_loss = F.mse_loss(outputs["NDVI"], targets["NDVI"])
        total_loss += ndvi_aux_weight * ndvi_loss
        loss_details["aux_NDVI"] = ndvi_loss.item()

    loss_details["total_loss"] = total_loss.item()
    return total_loss, loss_details


# ============================================================
# CLASS VERSION (FOR CV / MULTI-MODEL)
# ============================================================
class BiomassLoss(nn.Module):
    def __init__(
        self,
        weights,
        height_aux_weight=0.05,
        ndvi_aux_weight=0.02
    ):
        super().__init__()
        self.weights = weights
        self.height_aux_weight = height_aux_weight
        self.ndvi_aux_weight = ndvi_aux_weight

    def forward(self, outputs, targets):
        total_loss = 0.0
        loss_details = {}

        # ---- Main biomass loss (log-space) ----
        for key, w in self.weights.items():
            pred = torch.log1p(outputs[key])
            true = torch.log1p(targets[key])
            mse = F.mse_loss(pred, true)
            total_loss += w * mse
            loss_details[f"mse_{key}"] = mse.item()

        # ---- Optional Height aux ----
        if "Height" in outputs and "Height" in targets:
            height_loss = F.mse_loss(outputs["Height"], targets["Height"])
            total_loss += self.height_aux_weight * height_loss
            loss_details["aux_Height"] = height_loss.item()

        # ---- Optional NDVI aux ----
        if "NDVI" in outputs and "NDVI" in targets:
            ndvi_loss = F.mse_loss(outputs["NDVI"], targets["NDVI"])
            total_loss += self.ndvi_aux_weight * ndvi_loss
            loss_details["aux_NDVI"] = ndvi_loss.item()

        loss_details["total_loss"] = total_loss.item()
        return total_loss, loss_details
