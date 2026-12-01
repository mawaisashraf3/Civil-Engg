"""Recover lane polylines from foreground and instance embeddings."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Lane:
    points: np.ndarray
    confidence: float
    track_id: int | None = None
    predicted: bool = False


def row_centers(xs, ys, weights):
    sums = np.bincount(ys, weights=weights)
    used = np.flatnonzero(sums)
    horizontal = np.bincount(ys, weights=xs * weights, minlength=len(sums))
    return np.column_stack((horizontal[used] / sums[used], used))


def decode(logits, embeddings, center, config):
    """Cluster high-confidence pixels and compute a weighted center for each row."""
    probability = logits.detach().float().sigmoid().cpu().numpy().squeeze(0)
    center = center.detach().float().sigmoid().cpu().numpy().squeeze(0)
    embedding = embeddings.detach().float().cpu().numpy()
    height, width = probability.shape
    ys, xs = np.nonzero(probability >= config.threshold)
    if not len(xs):
        return [], probability
    scores = probability[ys, xs]
    centers = center[ys, xs]
    vectors = embedding[:, ys, xs].T
    priority = scores * (0.5 + 0.5 * centers)
    order = np.argsort(-priority, kind="stable")
    active = np.ones(len(xs), dtype=bool)
    lanes = []
    seed_limit = min(len(order), config.max_lanes * 24)
    tried = 0
    for seed in order:
        if not active[seed]:
            continue
        tried += 1
        if tried > seed_limit or len(lanes) >= config.max_lanes:
            break
        distances = np.linalg.norm(vectors - vectors[seed], axis=1)
        members = active & (distances <= config.cluster_radius)
        if members.sum() >= config.min_pixels:
            prototype = np.average(vectors[members], axis=0, weights=priority[members])
            members = active & (
                np.linalg.norm(vectors - prototype, axis=1) <= config.cluster_radius
            )
        if members.sum() < config.min_pixels:
            active[members] = False
            active[seed] = False
            continue
        # Disconnected fragments belonging to the same embedding may form a dashed lane.
        points = row_centers(xs[members], ys[members], priority[members])
        active[members] = False
        if len(points) >= 3:
            points /= [max(width - 1, 1), max(height - 1, 1)]
            lanes.append(Lane(points, float(scores[members].mean())))
    return lanes, probability


def lane_mask(lanes, shape, thickness):
    mask = np.zeros(shape, dtype=np.uint8)
    h, w = shape
    for lane in lanes:
        points = np.rint(lane.points * [w - 1, h - 1])
        points = np.clip(points, -1e5, 1e5).astype(np.int32)
        cv2.polylines(mask, [points], False, 1, thickness)
    return mask
