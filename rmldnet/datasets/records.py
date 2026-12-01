"""Canonical file records for lane annotations and sequence provenance."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Record:
    image: str
    lanes: tuple
    group: str
    frame: int | None = None
    timestamp: float | None = None
    scenario: str = "unspecified"
    source: str | None = None
    clean: str | None = None

    def __post_init__(self):
        if not self.image or not self.group:
            raise ValueError("Each annotation needs an image and acquisition group")
        if self.frame is not None and self.frame < 0:
            raise ValueError("Frame index must be nonnegative")
        if self.timestamp is not None and (not np.isfinite(self.timestamp) or self.timestamp < 0):
            raise ValueError("Invalid timestamp")
        object.__setattr__(self, "lanes", normalize_lanes(self.lanes))

    def to_dict(self):
        return asdict(self)


def normalize_lanes(lanes):
    lanes_out = []
    for lane in lanes:
        points = np.asarray(lane, dtype=np.float64)
        if points.size == 0:
            continue
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Expected finite (x,y) coordinate pairs")
        if len(points) >= 2:
            lanes_out.append(tuple(map(tuple, points.tolist())))
    return tuple(lanes_out)


def root_path(root, name):
    root = Path(root).resolve()
    path = (root / name.replace(chr(92), "/").lstrip("/")).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Dataset entry escapes root: {name}")
    return path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        for index, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{index} {error.msg}") from error


def write_records(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), allow_nan=False) + "\n")
