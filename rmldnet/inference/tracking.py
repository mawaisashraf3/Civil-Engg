"""Sequence-local Kalman state, confidence-scaled measurement and gated assignment."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .lanes import Lane

# y_ref is the lower image anchor; q increases toward the horizon.
Y_REF = 0.85
OBSERVATION = np.eye(4)[:3]


def lane_measurement(points):
    q = Y_REF - points[:, 1]
    if len(points) < 3 or np.ptp(q) < 0.025:
        return None
    design = np.column_stack((np.ones(len(q)), q, 0.5 * q**2))
    state, _, rank, _ = np.linalg.lstsq(design, points[:, 0], rcond=None)
    return state if rank == 3 else None


def transition(dt):
    return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1]], dtype=float)


@dataclass
class Track:
    id: int
    state: np.ndarray
    covariance: np.ndarray
    y_min: float
    y_max: float
    confidence: float
    hits: int = 1
    misses: int = 0

    def predict(self, elapsed, process_noise):
        dynamics = transition(elapsed)
        self.state = dynamics @ self.state
        self.covariance = dynamics @ self.covariance @ dynamics.T + np.diag(process_noise) * elapsed

    def innovation(self, measurement, measurement_noise):
        z, confidence, _, _ = measurement
        r = np.diag(measurement_noise) / max(confidence, 0.1)
        residual = z - OBSERVATION @ self.state
        covariance = OBSERVATION @ self.covariance @ OBSERVATION.T + r
        return residual, covariance, r

    def update(self, measurement, measurement_noise):
        residual, innovation, r = self.innovation(measurement, measurement_noise)
        gain = np.linalg.solve(innovation, OBSERVATION @ self.covariance).T
        self.state += gain @ residual
        residual_map = np.eye(4) - gain @ OBSERVATION
        self.covariance = residual_map @ self.covariance @ residual_map.T + gain @ r @ gain.T
        self.confidence, self.y_min, self.y_max = measurement[1:]
        self.hits += 1
        self.misses = 0

    def as_lane(self):
        y = np.linspace(self.y_min, self.y_max, 32)
        q = Y_REF - y
        position, slope, curvature, _ = self.state
        x = position + slope * q + 0.5 * curvature * q**2
        inside = (x >= 0) & (x <= 1)
        if inside.sum() < 2:
            return None
        return Lane(
            np.column_stack((x[inside], y[inside])),
            self.confidence * (0.85**self.misses),
            self.id,
            self.misses > 0,
        )


class LaneTracker:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.previous_time = None

    def associate(self, measurements):
        costs = np.full((len(self.tracks), len(measurements)), 1e8)
        for i, track in enumerate(self.tracks):
            for j, measurement in enumerate(measurements):
                if min(track.y_max, measurement[3]) <= max(track.y_min, measurement[2]):
                    continue
                residual, covariance, _ = track.innovation(
                    measurement, self.config.measurement_noise
                )
                distance = residual @ np.linalg.solve(covariance, residual)
                if distance <= self.config.gate:
                    costs[i, j] = distance
        row, column = linear_sum_assignment(costs)
        return [(i, j) for i, j in zip(row, column) if costs[i, j] < 1e8]

    def step(self, lanes, timestamp):
        if not np.isfinite(timestamp) or (
            self.previous_time is not None and timestamp <= self.previous_time
        ):
            raise ValueError("Timestamps must be finite and strictly increasing")
        elapsed = 0 if self.previous_time is None else timestamp - self.previous_time
        if elapsed > self.config.max_gap:
            self.tracks.clear()
        self.previous_time = timestamp
        measurements = []
        for lane in lanes:
            observed = lane_measurement(lane.points)
            if observed is not None:
                ys = lane.points[:, 1]
                measurements.append((observed, lane.confidence, ys.min(), ys.max()))
        for track in self.tracks:
            track.predict(elapsed, self.config.process_noise)
            track.misses += 1
        matches = self.associate(measurements)
        for i, j in matches:
            self.tracks[i].update(measurements[j], self.config.measurement_noise)
        matched = {j for _, j in matches}
        self.tracks = [
            track
            for track in self.tracks
            if track.misses <= self.config.max_misses
            and (track.hits >= self.config.min_hits or not track.misses)
        ]
        for j, (z, confidence, lower, upper) in enumerate(measurements):
            if j in matched or confidence < self.config.start_confidence:
                continue
            self.tracks.append(
                Track(
                    self.next_id,
                    np.r_[z, 0.0],
                    np.diag(self.config.initial_noise),
                    lower,
                    upper,
                    confidence,
                )
            )
            self.next_id += 1
        lanes = [track.as_lane() for track in self.tracks if track.hits >= self.config.min_hits]
        return [lane for lane in lanes if lane is not None]
