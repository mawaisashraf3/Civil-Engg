"""Python 3 TuSimple scoring with exact frame coverage checks.

Behavioral reference: TuSimple/tusimple-benchmark at
d1f5ef1b6fff78c92c61864abcc07a9714900360, evaluate/lane.py.
"""

import math
from pathlib import Path

import numpy as np

from ..datasets.records import read_jsonl

_SCORER_REVISION = "d1f5ef1b6fff78c92c61864abcc07a9714900360"
_RUNTIME_GATE_MS = 200.0
_HORIZONTAL_TOLERANCE_PX = 20.0
_LANE_MATCH_FRACTION = 0.85


def _frames(path: str | Path, role: str) -> dict:
    frames = {}
    for record in read_jsonl(path):
        raw_file = record.get("raw_file") if isinstance(record, dict) else None
        if not isinstance(raw_file, str) or not raw_file.strip():
            raise ValueError(f"{role} record requires a nonempty raw_file in {path}")
        if raw_file in frames:
            raise ValueError(f"Duplicate raw_file in {role}: {raw_file}")
        frames[raw_file] = record
    return frames


def _samples(values, context: str) -> np.ndarray:
    if not isinstance(values, list) or any(type(value) not in (int, float) for value in values):
        raise ValueError(f"{context} must be a list of finite numbers")
    try:
        coordinates = np.asarray(values, dtype=np.float64)
    except OverflowError as error:
        raise ValueError(f"{context} must be a list of finite numbers") from error
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{context} must be a list of finite numbers")
    return coordinates


def _lanes(record: dict, sample_count: int, context: str) -> np.ndarray:
    lanes = record.get("lanes")
    if not isinstance(lanes, list):
        raise ValueError(f"{context} lanes must be a list")
    coordinates = [_samples(lane, f"{context} lane") for lane in lanes]
    if any(lane.size != sample_count for lane in coordinates):
        raise ValueError(f"{context} lanes must have one x coordinate per h_samples row")
    return np.asarray(coordinates, dtype=np.float64).reshape(-1, sample_count)


def _runtime(record: dict, raw_file: str) -> float:
    value = record.get("run_time")
    message = f"Prediction {raw_file} requires finite, nonnegative run_time in milliseconds"
    if type(value) not in (int, float):
        raise ValueError(message)
    try:
        duration = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(message)
    return duration


def _pixel_tolerance(rows: np.ndarray, lane: np.ndarray) -> float:
    visible = lane >= 0
    if visible.sum() < 2:
        return _HORIZONTAL_TOLERANCE_PX

    # Fit lane x against row y with an intercept to estimate the lane angle.
    y = rows[visible]
    x = lane[visible]
    slope = np.linalg.lstsq((y - y.mean())[:, None], x - x.mean(), rcond=None)[0][0]
    return float(_HORIZONTAL_TOLERANCE_PX / np.cos(np.arctan(slope)))


def _frame_scores(
    detections: np.ndarray, truth: np.ndarray, rows: np.ndarray, runtime_gated: bool
) -> tuple[float, float, float]:
    if runtime_gated or len(detections) > len(truth) + 2:
        return 0.0, 0.0, 1.0

    # The historical scorer counts paired missing samples as a point match.
    predicted_x = np.where(detections >= 0, detections, -100.0)
    best_by_lane = []
    for lane in truth:
        expected_x = np.where(lane >= 0, lane, -100.0)
        close = np.abs(predicted_x - expected_x) < _pixel_tolerance(rows, lane)
        # Each label picks its own best detection. Detections can be reused.
        best_by_lane.append(close.mean(axis=1).max(initial=0.0))

    matches = sum(1 for accuracy in best_by_lane if accuracy >= _LANE_MATCH_FRACTION)
    accuracy = sum(best_by_lane)
    misses = len(truth) - matches
    if len(truth) > 4:
        accuracy -= min(best_by_lane)
        misses = max(0, misses - 1)

    expected = max(1, min(len(truth), 4))
    false_positive = (len(detections) - matches) / len(detections) if len(detections) else 0.0
    return float(accuracy / expected), false_positive, misses / expected


def score_tusimple(predictions: str | Path, labels: str | Path) -> dict:
    """Score matching lane JSONL files using the historical TuSimple frame averages.

    A subset yields protocol metrics over that subset. The false-positive rate
    retains the historical match-reuse behavior, which can produce negative
    values when multiple labels match one detection.
    """
    predicted_frames = _frames(predictions, "predictions")
    truth_frames = _frames(labels, "labels")
    if not truth_frames:
        raise ValueError("TuSimple labels contain no frames")

    missing = truth_frames.keys() - predicted_frames.keys()
    unexpected = predicted_frames.keys() - truth_frames.keys()
    if missing or unexpected:
        raise ValueError(
            f"Prediction coverage mismatch: {len(missing)} missing, {len(unexpected)} unexpected"
        )

    total_accuracy = total_fp = total_fn = 0.0
    gated_images = 0
    for raw_file, prediction in predicted_frames.items():
        truth = truth_frames[raw_file]
        rows = _samples(truth.get("h_samples"), f"Label {raw_file} h_samples")
        if not rows.size:
            raise ValueError(f"Label {raw_file} requires at least one h_samples row")
        if "h_samples" in prediction:
            predicted_rows = _samples(prediction["h_samples"], f"Prediction {raw_file} h_samples")
            if not np.array_equal(predicted_rows, rows):
                raise ValueError(f"Prediction h_samples do not match the label for {raw_file}")

        detections = _lanes(prediction, rows.size, f"Prediction {raw_file}")
        expected = _lanes(truth, rows.size, f"Label {raw_file}")
        runtime_gated = _runtime(prediction, raw_file) > _RUNTIME_GATE_MS
        gated_images += int(runtime_gated)
        accuracy, false_positive, false_negative = _frame_scores(
            detections, expected, rows, runtime_gated
        )
        total_accuracy += accuracy
        total_fp += false_positive
        total_fn += false_negative

    frames = len(truth_frames)
    return {
        "frames": frames,
        "accuracy": total_accuracy / frames,
        "false_positive_rate": total_fp / frames,
        "false_negative_rate": total_fn / frames,
        "runtime_gate_ms": _RUNTIME_GATE_MS,
        "runtime_gated_images": gated_images,
        "scorer_reference_revision": _SCORER_REVISION,
    }
