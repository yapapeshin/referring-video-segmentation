import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion

def jaccard(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else inter / union

def boundary_f(pred, gt, slack_ratio=0.008):
    def bound(m):
        return m & ~binary_erosion(m, iterations=1) if m.sum() else m
    pb, gb = bound(pred), bound(gt)
    if pb.sum() == 0 and gb.sum() == 0: return 1.0
    if pb.sum() == 0 or gb.sum() == 0:  return 0.0
    slack = slack_ratio * np.hypot(*pred.shape)
    prec = (distance_transform_edt(~gb)[pb] <= slack).mean()
    rec  = (distance_transform_edt(~pb)[gb] <= slack).mean()
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

def sequence_scores(pred_masks, gt_masks):
    J = np.mean([jaccard(p, g) for p, g in zip(pred_masks, gt_masks)])
    F = np.mean([boundary_f(p, g) for p, g in zip(pred_masks, gt_masks)])
    return float(J), float(F)