from __future__ import annotations

import numpy as np


Array = np.ndarray


def dice_score(pred: Array, target: Array) -> float:
    pred = pred.astype(bool)
    target = target.astype(bool)
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, target).sum() / denom)


def iou_score(pred: Array, target: Array) -> float:
    pred = pred.astype(bool)
    target = target.astype(bool)
    union = np.logical_or(pred, target).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, target).sum() / union)


def precision_score(pred: Array, target: Array) -> float:
    pred = pred.astype(bool)
    target = target.astype(bool)
    positives = pred.sum()
    if positives == 0:
        return 1.0 if target.sum() == 0 else 0.0
    return float(np.logical_and(pred, target).sum() / positives)


def recall_score(pred: Array, target: Array) -> float:
    pred = pred.astype(bool)
    target = target.astype(bool)
    positives = target.sum()
    if positives == 0:
        return 1.0
    return float(np.logical_and(pred, target).sum() / positives)
