"""Dataset adapters and common manifest tools."""

from pathlib import Path

from . import bdd100k, culane, foggylane, tusimple
from .records import Record, read_jsonl

ADAPTERS = {
    "bdd100k": bdd100k.load,
    "culane": culane.load,
    "foggylane": foggylane.load,
    "tusimple": tusimple.load,
}


def read_splits(config):
    if not config.manifests:
        raise ValueError("Configure data.manifests with named splits and annotation paths")
    if not config.manifests.keys() <= {"train", "val", "test"}:
        raise ValueError("Use only train, val and test as manifest keys")
    splits = {}
    for name, paths in config.manifests.items():
        paths = [paths] if isinstance(paths, str) else paths
        records = []
        for value in paths:
            path = Path(value)
            if config.name == "canonical":
                records.extend(Record(**item) for item in read_jsonl(path))
            else:
                if config.name not in ADAPTERS:
                    raise ValueError(f"Unknown dataset {config.name!r}")
                records.extend(ADAPTERS[config.name](config.root, path))
        splits[name] = records
    return splits
