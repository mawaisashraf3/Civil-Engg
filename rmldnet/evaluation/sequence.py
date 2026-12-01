"""Temporal protocol requiring ordered, consecutive observations per clip."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .metrics import lane_matches, ratio


def contiguous_records(records):
    groups = defaultdict(list)
    for record in records:
        groups[record.group].append(record)
    for group, frames in sorted(groups.items()):
        if len(frames) < 2 or any(row.frame is None or row.timestamp is None for row in frames):
            raise ValueError(f"{group} needs multiple frames with frame index and timestamp")
        ordered = sorted(frames, key=lambda row: row.frame)
        for a, b in zip(ordered, ordered[1:]):
            if b.frame != a.frame + 1 or b.timestamp <= a.timestamp:
                raise ValueError(f"{group} has missing, duplicate, or unordered timestamps/indices")
        yield group, ordered


def at_rows(lane, rows):
    order = np.argsort(lane.points[:, 1])
    x, y = lane.points[order].T
    return np.interp(rows, y, x, left=np.nan, right=np.nan)


def displacement(a, b, rows):
    difference = at_rows(a, rows) - at_rows(b, rows)
    shared = np.isfinite(difference)
    return float(np.mean(np.abs(difference[shared]))) if shared.sum() >= 3 else np.inf


def link_geometry(a, b, rows, gate):
    matrix = np.asarray([[displacement(x, y, rows) for y in b] for x in a])
    if not a or not b:
        return []
    valid = matrix <= gate
    i, j = linear_sum_assignment(np.where(valid, matrix, 1e6))
    return [(x, y) for x, y in zip(i, j) if valid[x, y]]


class TemporalScores:
    def __init__(self, shape, width, threshold=0.5, truth_gate=0.10):
        self.shape, self.width = shape, width
        self.threshold, self.truth_gate = threshold, truth_gate
        self.rows = np.linspace(0.35, 0.95, 25)
        self.reset()
        self.frames = 0
        self.truth_links = 0
        self.continuous = 0
        self.id_changes = 0
        self.id_links = 0
        self.error_sum = 0.0
        self.error_rows = 0
        self.predicted_only = 0

    def reset(self):
        self.previous = None

    def step(self, predictions, truth):
        paired = {
            j: predictions[i]
            for i, j, _ in lane_matches(predictions, truth, self.shape, self.width, self.threshold)
        }
        self.frames += 1
        self.predicted_only += sum(lane.predicted for lane in predictions)
        if self.previous is not None:
            earlier_truth, earlier_paired = self.previous
            links = link_geometry(earlier_truth, truth, self.rows, self.truth_gate)
            self.truth_links += len(links)
            for i, j in links:
                if i not in earlier_paired or j not in paired:
                    continue
                self.continuous += 1
                old, new = earlier_paired[i], paired[j]
                if old.track_id is not None and new.track_id is not None:
                    self.id_links += 1
                    self.id_changes += old.track_id != new.track_id
                predicted_delta = at_rows(new, self.rows) - at_rows(old, self.rows)
                truth_delta = at_rows(truth[j], self.rows) - at_rows(earlier_truth[i], self.rows)
                error = np.abs(predicted_delta - truth_delta)
                valid = np.isfinite(error)
                self.error_sum += float(error[valid].sum())
                self.error_rows += int(valid.sum())
        self.previous = (truth, paired)

    def report(self):
        return {
            "frames": self.frames,
            "ground_truth_links": self.truth_links,
            "paired_links": self.continuous,
            "continuity": ratio(self.continuous, self.truth_links),
            "id_changes": self.id_changes,
            "id_links": self.id_links,
            "id_change_rate": ratio(self.id_changes, self.id_links) if self.id_links else None,
            "mean_normalized_motion_error": ratio(self.error_sum, self.error_rows)
            if self.error_rows
            else None,
            "motion_error_rows": self.error_rows,
            "predicted_only_outputs": self.predicted_only,
        }
