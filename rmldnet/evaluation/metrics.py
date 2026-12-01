"""Micro-aggregated binary metrics and one-to-one lane instance metrics."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..inference.lanes import lane_mask


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def update(self, prediction, truth):
        prediction, truth = np.asarray(prediction, dtype=bool), np.asarray(truth, dtype=bool)
        if prediction.shape != truth.shape:
            raise ValueError("Evaluation inputs must have equal shapes")
        self.tp += int((prediction & truth).sum())
        self.fp += int((prediction & ~truth).sum())
        self.fn += int((~prediction & truth).sum())
        self.tn += int((~prediction & ~truth).sum())

    def detection(self):
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": ratio(self.tp, self.tp + self.fp),
            "recall": ratio(self.tp, self.tp + self.fn),
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
        }

    def segmentation(self):
        foreground = ratio(self.tp, self.tp + self.fp + self.fn)
        background = ratio(self.tn, self.tn + self.fp + self.fn)
        return {
            **self.detection(),
            "tn": self.tn,
            "foreground_iou": foreground,
            "background_iou": background,
            "miou": (foreground + background) / 2,
            "accuracy": ratio(self.tp + self.tn, self.tp + self.tn + self.fp + self.fn),
        }


def lane_matches(predicted, expected, shape, thickness, threshold=0.5):
    masks_p = [lane_mask([lane], shape, thickness).astype(bool) for lane in predicted]
    masks_g = [lane_mask([lane], shape, thickness).astype(bool) for lane in expected]
    scores = np.zeros((len(masks_p), len(masks_g)))
    for i, p in enumerate(masks_p):
        for j, g in enumerate(masks_g):
            scores[i, j] = ratio((p & g).sum(), (p | g).sum())
    valid = scores >= threshold
    cardinality_weight = min(scores.shape) + 1
    row, column = linear_sum_assignment(-(valid * cardinality_weight + scores))
    return [(i, j, float(scores[i, j])) for i, j in zip(row, column) if valid[i, j]]


def lane_truth(record, shape):
    from ..inference.lanes import Lane

    h, w = shape
    return [
        Lane(np.asarray(points) / [max(w - 1, 1), max(h - 1, 1)], 1.0) for points in record.lanes
    ]


def lane_counts(predicted, labels, image_shape, evaluation_shape, width, threshold=0.5):
    truth = lane_truth(labels, image_shape)
    matches = lane_matches(predicted, truth, evaluation_shape, width, threshold)
    tp = len(matches)
    return Counts(tp, len(predicted) - tp, len(truth) - tp), matches


def harmonic_interval(precision, recall, decimals=1):
    """F1 range compatible with independently rounded percentage inputs."""
    half = 0.5 * 10 ** (-decimals)
    low_p, low_r = max(0, precision - half), max(0, recall - half)
    high_p, high_r = min(100, precision + half), min(100, recall + half)
    return (ratio(2 * low_p * low_r, low_p + low_r), ratio(2 * high_p * high_r, high_p + high_r))


def harmonic_audit(precision, recall, reported, decimals=1):
    if not all(math.isfinite(x) and 0 <= x <= 100 for x in (precision, recall, reported)):
        raise ValueError("Percentages must be finite and lie in [0,100]")
    value = ratio(2 * precision * recall, precision + recall)
    low, high = harmonic_interval(precision, recall, decimals)
    half = 0.5 * 10 ** (-decimals)
    return {
        "harmonic_f1_percent": round(value, 4),
        "difference_pp": round(reported - value, 4),
        "compatible_after_rounding": reported + half >= low and reported - half <= high,
    }
