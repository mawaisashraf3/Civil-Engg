"""Convert native annotations to canonical JSON lines with acquisition metadata."""

from dataclasses import replace

from . import read_splits
from .records import read_jsonl, write_records


def attach_provenance(records, path, require_source=False):
    fields = {"group", "source", "frame", "timestamp", "scenario", "clean"}
    metadata = {}
    if path:
        for item in read_jsonl(path):
            image = item.pop("image")
            if item.keys() - fields:
                raise ValueError(
                    f"Unexpected provenance fields for {image}: {item.keys() - fields}"
                )
            if image in metadata:
                raise ValueError(f"Duplicate provenance row: {image}")
            metadata[image] = item
    result = []
    for record in records:
        updated = replace(record, **metadata.pop(record.image, {}))
        if require_source and not updated.source:
            raise ValueError(f"Original acquisition identifier is required for {updated.image}")
        result.append(updated)
    if metadata:
        raise ValueError(f"Provenance references unknown images: {list(metadata)[:5]}")
    return result


def convert(config, split, output, provenance=None, require_source=False):
    records = read_splits(config)[split]
    records = attach_provenance(records, provenance, require_source)
    write_records(records, output)
    return {
        "output": str(output),
        "images": len(records),
        "acquisitions": len({item.source or item.group for item in records}),
    }
