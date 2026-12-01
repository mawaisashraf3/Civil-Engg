"""Controlled scoring bridge for upstream models with independent runtimes."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..datasets import read_splits
from ..datasets.integrity import check_splits
from ..datasets.preprocessing import read_rgb
from ..datasets.records import read_jsonl, root_path
from ..inference.lanes import Lane
from .metrics import Counts, lane_counts
from .runner import update_counts


def index_predictions(path):
    results = {}
    for row in read_jsonl(path):
        name = row["image"]
        if name in results:
            raise ValueError(f"Repeated prediction for {name}")
        lanes = []
        for points in row["lanes"]:
            geometry = np.asarray(points, dtype=float)
            if geometry.ndim != 2 or geometry.shape[1] != 2 or len(geometry) < 2:
                raise ValueError(f"Lane needs at least two normalized (x, y) points: {name}")
            if not np.isfinite(geometry).all() or (geometry < 0).any() or (geometry > 1).any():
                raise ValueError(f"Lane coordinates are outside [0, 1]: {name}")
            lanes.append(Lane(geometry, 1.0))
        results[name] = lanes
    return results


def score_external(path, data, split, label, revision):
    if not label or not revision:
        raise ValueError("Record the model and upstream revision before scoring")
    predictions = index_predictions(path)
    splits = read_splits(data)
    audit = check_splits(splits, data.root)
    if audit["errors"]:
        raise ValueError("; ".join(audit["errors"][:5]))
    expected = splits[split]
    images = {item.image for item in expected}
    missing, extra = images - predictions.keys(), predictions.keys() - images
    if missing or extra:
        raise ValueError(
            f"Prediction coverage mismatch: {len(missing)} missing, {len(extra)} unexpected"
        )
    counts = Counts()
    scenarios = defaultdict(Counts)
    shape = data.height, data.width
    for record in expected:
        image = read_rgb(root_path(data.root, record.image))
        result, _ = lane_counts(
            predictions[record.image], record, image.shape[:2], shape, data.line_width
        )
        update_counts(counts, result)
        update_counts(scenarios[record.scenario], result)
    return {
        "model": label,
        "revision": revision,
        "dataset": data.name,
        "split": split,
        "prediction_sha256": sha256(Path(path).read_bytes()).hexdigest(),
        "split_fingerprint": audit["splits"][split]["fingerprint"],
        "frames": len(expected),
        "raster_size": list(shape),
        "line_width": data.line_width,
        "lane_iou_threshold": 0.5,
        "instances": counts.detection(),
        "scenarios": {name: score.detection() for name, score in scenarios.items()},
    }
