"""TuSimple JSON lines with h_samples and negative missing x coordinates."""

from pathlib import PurePosixPath

from .records import Record, read_jsonl


def load(root, manifest):
    for item in read_jsonl(manifest):
        path = PurePosixPath(item["raw_file"])
        lanes = []
        for lane in item["lanes"]:
            if len(lane) != len(item["h_samples"]):
                raise ValueError(f"Coordinate count differs from h_samples: {path}")
            lanes.append([(x, y) for x, y in zip(lane, item["h_samples"]) if x >= 0])
        group = item.get("source_clip", str(path.parent))
        frame = int(path.stem) if path.stem.isdecimal() else None
        yield Record(
            str(path),
            lanes,
            group,
            frame,
            item.get("timestamp"),
            item.get("scenario", "highway"),
            item.get("source"),
        )
