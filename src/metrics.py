import numpy as np
import pandas as pd


def weighted_r2_global(y_true, y_pred, sample_weights):
    """
    Calculate globally weighted R² as per competition metric.
    
    This computes a single R² over all (image, target) pairs together,
    with per-row weights applied.
    
    Args:
        y_true: array-like, ground truth values
        y_pred: array-like, predicted values
        sample_weights: array-like, weights for each sample
        
    Returns:
        float: weighted R² score
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sample_weights = np.asarray(sample_weights)
    
    # Weighted mean of ground truth
    y_mean = np.average(y_true, weights=sample_weights)
    
    # Weighted residual sum of squares
    ss_res = np.sum(sample_weights * (y_true - y_pred) ** 2)
    
    # Weighted total sum of squares
    ss_tot = np.sum(sample_weights * (y_true - y_mean) ** 2)
    
    # R² = 1 - (SS_res / SS_tot)
    r2 = 1.0 - (ss_res / (ss_tot + 1e-9))
    
    return r2


def compute_competition_metric(pred_df, true_df):
    """
    Compute competition metric from DataFrames.
    
    Args:
        pred_df: DataFrame with columns ['sample_id', 'target']
        true_df: DataFrame with columns ['sample_id', 'target', 'target_name']
        
    Returns:
        float: weighted R² score
    """
    # Competition weights per target
    TARGET_WEIGHTS = {
        'Dry_Green_g': 0.1,
        'Dry_Dead_g': 0.1,
        'Dry_Clover_g': 0.1,
        'GDM_g': 0.2,
        'Dry_Total_g': 0.5,
    }
    
    # Merge predictions with ground truth
    merged = pred_df.merge(
        true_df[['sample_id', 'target', 'target_name']],
        on='sample_id',
        suffixes=('_pred', '_true')
    )
    
    # Get weights for each row
    merged['weight'] = merged['target_name'].map(TARGET_WEIGHTS)
    
    # Compute weighted R²
    score = weighted_r2_global(
        merged['target_true'].values,
        merged['target_pred'].values,
        merged['weight'].values
    )
    
    return score


def convert_model_outputs_to_biomass(preds_dict):
    """
    Convert model outputs (log_total + fractions) to actual biomass values.
    
    Args:
        preds_dict: dict with keys 'log_total', 'frac_green', 'frac_dead', 
                   'frac_clover', 'frac_gdm'
                   
    Returns:
        dict with keys 'Dry_Total_g', 'Dry_Green_g', 'Dry_Dead_g', 
        'Dry_Clover_g', 'GDM_g'
    """
    import torch
    
    if isinstance(preds_dict['log_total'], torch.Tensor):
        total = torch.expm1(preds_dict['log_total']).clamp(min=0)
        
        return {
            'Dry_Total_g': total,
            'Dry_Green_g': preds_dict['frac_green'] * total,
            'Dry_Dead_g': preds_dict['frac_dead'] * total,
            'Dry_Clover_g': preds_dict['frac_clover'] * total,
            'GDM_g': preds_dict['frac_gdm'] * total,
        }
    else:
        # NumPy version
        total = np.expm1(preds_dict['log_total']).clip(min=0)
        
        return {
            'Dry_Total_g': total,
            'Dry_Green_g': preds_dict['frac_green'] * total,
            'Dry_Dead_g': preds_dict['frac_dead'] * total,
            'Dry_Clover_g': preds_dict['frac_clover'] * total,
            'GDM_g': preds_dict['frac_gdm'] * total,
        }

