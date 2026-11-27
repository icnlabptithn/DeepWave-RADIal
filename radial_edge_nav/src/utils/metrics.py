import numpy as np


def confusion_binary(pred: np.ndarray, gt: np.ndarray):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, np.logical_not(gt)).sum()
    fn = np.logical_and(np.logical_not(pred), gt).sum()
    tn = np.logical_and(np.logical_not(pred), np.logical_not(gt)).sum()
    return tp, fp, fn, tn


def f1_from_conf(tp, fp, fn, eps=1e-9):
    return (2 * tp) / (2 * tp + fp + fn + eps)


def iou_from_conf(tp, fp, fn, eps=1e-9):
    return tp / (tp + fp + fn + eps)


def compute_metrics_free_occ(prob_free: np.ndarray, gt_free: np.ndarray, thr: float = 0.5, eps: float = 1e-9):
    pred_free = prob_free >= thr
    gt_free = gt_free.astype(bool)

    tp, fp, fn, _ = confusion_binary(pred_free, gt_free)
    iou_free = iou_from_conf(tp, fp, fn, eps=eps)

    pred_occ = np.logical_not(pred_free)
    gt_occ = np.logical_not(gt_free)
    tp2, fp2, fn2, _ = confusion_binary(pred_occ, gt_occ)
    f1_occ = f1_from_conf(tp2, fp2, fn2, eps=eps)
    iou_occ = iou_from_conf(tp2, fp2, fn2, eps=eps)
    prec_occ = tp2 / (tp2 + fp2 + eps)
    rec_occ = tp2 / (tp2 + fn2 + eps)
    return {
        "iou_free": float(iou_free),
        "f1_occ": float(f1_occ),
        "iou_occ": float(iou_occ),
        "precision_occ": float(prec_occ),
        "recall_occ": float(rec_occ),
    }


def pr_curve(prob_occ: np.ndarray, gt_occ: np.ndarray, n_thresh: int = 101):
    thresholds = np.linspace(0.0, 1.0, n_thresh, dtype=np.float32)
    precision = np.zeros_like(thresholds)
    recall = np.zeros_like(thresholds)

    gt_occ = gt_occ.astype(bool).reshape(-1)
    prob_occ = prob_occ.astype(np.float32).reshape(-1)

    P = gt_occ.sum()
    for k, t in enumerate(thresholds):
        pred = prob_occ >= t
        tp = np.logical_and(pred, gt_occ).sum()
        fp = np.logical_and(pred, ~gt_occ).sum()
        precision[k] = tp / (tp + fp + 1e-9)
        recall[k] = tp / (P + 1e-9)
    return thresholds, precision, recall
