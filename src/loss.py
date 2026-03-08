import torch
import torch.nn as nn
import torch.nn.functional as F


class BiomassLoss(nn.Module):
    """
    Weighted, physics-aware, collapse-proof loss.
    """

    def __init__(self):
        super().__init__()

    def forward(self, preds, targets):
        # ---------- reconstruct ----------
        total = torch.expm1(preds["log_total"]).clamp(min=0)

        green  = preds["frac_green"]  * total
        dead   = preds["frac_dead"]   * total
        clover = preds["frac_clover"] * total
        gdm    = preds["frac_gdm"]    * total

        # ---------- PRIMARY SCALE ANCHORS ----------
        loss = 0.0

        # log-space anchor (stability)
        loss += 0.5 * F.mse_loss(
            preds["log_total"],
            torch.log1p(targets["Dry_Total_g"])
        )

        # linear-space anchor (PREVENTS COLLAPSE)
        loss += 0.5 * F.mse_loss(
            total,
            targets["Dry_Total_g"]
        )

        # ---------- COMPONENT LOSSES ----------
        loss += 0.1 * F.mse_loss(green, targets["Dry_Green_g"])
        loss += 0.1 * F.mse_loss(dead, targets["Dry_Dead_g"])
        loss += 0.1 * F.mse_loss(clover, targets["Dry_Clover_g"])
        loss += 0.2 * F.mse_loss(gdm, targets["GDM_g"])

        # ---------- PHYSICS CONSISTENCY ----------
        loss += 0.3 * F.l1_loss(green + dead + clover, total)
        loss += 0.3 * F.l1_loss(gdm, green + clover)

        return loss
