"""Pixel-wise binary segmentation metrics for the move class."""
import torch


def confusion_counts(logits, target, threshold=0.5):
    """Return (TP, FP, FN, TN) pixel counts, predictions = sigmoid(logits) > threshold."""
    pred = torch.sigmoid(logits) > threshold
    target = target > 0.5
    tp = (pred & target).sum().item()
    fp = (pred & ~target).sum().item()
    fn = (~pred & target).sum().item()
    tn = (~pred & ~target).sum().item()
    return tp, fp, fn, tn


def compute_metrics(tp, fp, fn, tn, eps=1e-8):
    """Metrics of the move class from accumulated pixel counts."""
    return {
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps),
        "f1": 2 * tp / (2 * tp + fp + fn + eps),
        "iou": tp / (tp + fp + fn + eps),
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
    }


def format_metrics(metrics):
    return " ".join(f"{k}={v:.3f}" for k, v in metrics.items())
