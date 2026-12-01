"""Export predictions for the original TuSimple and CULane evaluators."""

import json
from pathlib import Path

import numpy as np

from ..datasets import read_splits
from ..datasets.preprocessing import read_rgb
from ..datasets.records import read_jsonl, root_path
from ..inference.predictor import Predictor
from .sequence import at_rows


def tusimple_export(predictor, manifests, root, output):
    paths = [manifests] if isinstance(manifests, str) else manifests
    with Path(output).open("w", encoding="utf8") as handle:
        for manifest in paths:
            for item in read_jsonl(manifest):
                image = read_rgb(root_path(root, item["raw_file"]))
                h, w = image.shape[:2]
                prediction = predictor.predict(image)
                rows = np.asarray(item["h_samples"]) / max(h - 1, 1)
                lanes = []
                for lane in prediction.lanes:
                    x = at_rows(lane, rows) * (w - 1)
                    lanes.append(np.rint(np.where(np.isfinite(x), x, -2)).astype(int).tolist())
                handle.write(
                    json.dumps(
                        {
                            "raw_file": item["raw_file"],
                            "h_samples": item["h_samples"],
                            "lanes": lanes,
                            "run_time": sum(prediction.stages_ms.values()),
                        }
                    )
                    + "\n"
                )


def culane_export(predictor, records, root, output):
    for record in records:
        image = read_rgb(root_path(root, record.image))
        h, w = image.shape[:2]
        prediction = predictor.predict(image)
        destination = root_path(output, str(Path(record.image).with_suffix(".lines.txt")))
        destination.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            " ".join(f"{coordinate:.2f}" for coordinate in (lane.points * [w - 1, h - 1]).ravel())
            for lane in prediction.lanes
        ]
        destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf8")


def export(checkpoint, data, split, output, device):
    predictor = Predictor.from_checkpoint(checkpoint, device)
    if data.name == "tusimple":
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        tusimple_export(predictor, data.manifests[split], data.root, output)
    elif data.name == "culane":
        culane_export(predictor, read_splits(data)[split], data.root, output)
    else:
        raise ValueError("Official export supports TuSimple and CULane")
