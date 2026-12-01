"""Evaluation on labeled frames, with opt-in contiguous sequence inference."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..datasets import read_splits
from ..datasets.integrity import check_splits
from ..datasets.preprocessing import rasterize, read_rgb
from ..datasets.records import root_path
from ..inference.lanes import lane_mask
from ..inference.media import encode_png, overlay
from ..inference.predictor import Predictor
from .metrics import Counts, lane_counts, lane_truth
from .sequence import TemporalScores, contiguous_records


def update_counts(target, delta):
    target.tp += delta.tp
    target.fp += delta.fp
    target.fn += delta.fn
    target.tn += delta.tn


def export_example(folder, index, image, prediction, labels, counts):
    folder.mkdir(parents=True, exist_ok=True)
    expected = overlay(image, lane_truth(labels, image.shape[:2]))
    actual = overlay(prediction.enhanced, prediction.lanes)
    path = folder / f"{index:06d}-fp{counts.fp}-fn{counts.fn}.png"
    path.write_bytes(encode_png(np.concatenate((expected, actual), axis=1)))
    return str(path)


def evaluate(
    checkpoint,
    data,
    split="test",
    device="auto",
    sequence=False,
    track=False,
    examples=None,
    example_limit=12,
    threshold=None,
    bypass_defog=False,
):
    predictor = Predictor.from_checkpoint(checkpoint, device, threshold, bypass_defog)
    splits = read_splits(data)
    if split not in splits:
        raise ValueError(f"No {split} manifest")
    audit = check_splits(splits, data.root)
    if audit["errors"]:
        raise ValueError("; ".join(audit["errors"][:5]))
    if track and not sequence:
        raise ValueError("Tracking evaluation requires ordered, contiguous sequences")
    # Keep model input resolution and evaluator raster resolution distinct.
    shape = (data.height, data.width)
    if sequence:
        groups = list(contiguous_records(splits[split]))
    else:
        groups = [("independent_frames", splits[split])]
    pixel = Counts()
    instance = Counts()
    scenarios = defaultdict(Counts)
    temporal = TemporalScores(shape, data.line_width) if sequence else None
    artifacts = []
    frame_count = 0
    for _, records in groups:
        tracker = predictor.new_tracker() if track else None
        if temporal:
            temporal.reset()
        for labels in records:
            image = read_rgb(root_path(data.root, labels.image))
            prediction = predictor.predict(image, tracker=tracker, timestamp=labels.timestamp)
            h, w = image.shape[:2]
            resized_lanes = [
                np.asarray(points)
                * [(shape[1] - 1) / max(w - 1, 1), (shape[0] - 1) / max(h - 1, 1)]
                for points in labels.lanes
            ]
            truth, _ = rasterize(resized_lanes, shape, data.line_width)
            if sequence:
                binary = lane_mask(prediction.lanes, shape, data.line_width)
            else:
                probability = cv2.resize(prediction.probability, shape[::-1])
                binary = probability >= predictor.config.inference.threshold
            pixel.update(binary, truth > 0)
            score, _ = lane_counts(
                prediction.lanes, labels, image.shape[:2], shape, data.line_width
            )
            update_counts(instance, score)
            update_counts(scenarios[labels.scenario], score)
            if temporal:
                temporal.step(prediction.lanes, lane_truth(labels, image.shape[:2]))
            if examples and len(artifacts) < example_limit and (score.fp or score.fn):
                path = export_example(Path(examples), frame_count, image, prediction, labels, score)
                artifacts.append(
                    {
                        "image": labels.image,
                        "comparison": path,
                        "false_positive": score.fp,
                        "false_negative": score.fn,
                    }
                )
            frame_count += 1
    return {
        "dataset": data.name,
        "split": split,
        "model": predictor.config.model.name,
        "device": str(predictor.device),
        "frames": frame_count,
        "tracking": track,
        "sequence": sequence,
        "defog_bypassed": bypass_defog,
        "raster_size": list(shape),
        "line_width": data.line_width,
        "pixel_threshold": predictor.config.inference.threshold,
        "pixel_source": "decoded_polylines" if sequence else "dense_network_probabilities",
        "lane_iou_threshold": 0.5,
        "pixels": pixel.segmentation(),
        "instances": instance.detection(),
        "scenarios": {key: value.detection() for key, value in scenarios.items()},
        "temporal": temporal.report() if temporal else None,
        "split_fingerprint": audit["splits"][split]["fingerprint"],
        "examples": artifacts,
    }


def tracking_comparison(checkpoint, data, split="test", device="auto"):
    return {
        name: evaluate(checkpoint, data, split, device, sequence=True, track=enabled)
        for name, enabled in (("frame", False), ("kalman", True))
    }
