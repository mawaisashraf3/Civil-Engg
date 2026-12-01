"""FoggyLane local annotation and acquisition manifest loader."""

from .culane import read_lanes
from .records import Record, read_jsonl, root_path


def load(root, manifest):
    for item in read_jsonl(manifest):
        values = dict(item)
        if "annotation" in values:
            values["lanes"] = read_lanes(root_path(root, values.pop("annotation")))
        yield Record(**values)
