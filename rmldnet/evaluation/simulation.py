"""A controlled noisy-observation experiment for temporal filter calibration."""

from dataclasses import replace

import numpy as np

from ..config import InferenceConfig
from ..inference.lanes import Lane
from ..inference.tracking import LaneTracker
from .sequence import TemporalScores


def simulated_lanes(frame, frames):
    y = np.linspace(0.30, 0.95, 26)
    drift = 0.02 * np.sin(frame * 2 * np.pi / frames)
    return [
        Lane(np.column_stack((x + slope * (y - 0.85) + drift, y)), 1.0, index)
        for index, (x, slope) in enumerate(((0.2, -0.32), (0.76, 0.32)), 1)
    ]


def evaluate_simulation(seed=42, frames=120, sigma=0.008, dropout=0.1):
    if frames < 3 or sigma < 0 or not 0 <= dropout < 1:
        raise ValueError("Use at least three frames, nonnegative jitter and dropout in [0, 1)")
    rng = np.random.default_rng(seed)
    config = replace(InferenceConfig(), min_hits=1)
    tracker = LaneTracker(config)
    raw, measured = TemporalScores((160, 256), 14), TemporalScores((160, 256), 14)
    dropped = 0
    for frame in range(frames):
        expected = simulated_lanes(frame, frames)
        detections = []
        for lane in expected:
            if rng.random() < dropout:
                dropped += 1
                continue
            geometry = lane.points.copy()
            geometry[:, 0] += rng.normal(0, sigma) + rng.normal(0, sigma / 4, len(geometry))
            detections.append(Lane(geometry, 0.9))
        tracked = tracker.step(detections, frame / 30)
        raw.step(detections, expected)
        measured.step(tracked, expected)
    return {
        "protocol": "synthetic_geometry",
        "seed": seed,
        "frames": frames,
        "fps": 30,
        "observation_noise_normalized_x": sigma,
        "configured_dropout_probability": dropout,
        "dropped_detections": dropped,
        "frame_only": raw.report(),
        "kalman": measured.report(),
    }
