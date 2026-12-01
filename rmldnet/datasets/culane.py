"""CULane list files and .lines.txt coordinates."""

from pathlib import PurePosixPath

from .records import Record, root_path


def read_lanes(path):
    lanes = []
    for index, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        coords = [float(value) for value in line.split()]
        if len(coords) % 2:
            raise ValueError(f"{path}:{index} odd number of coordinates")
        if coords:
            lanes.append(list(zip(coords[::2], coords[1::2])))
    return lanes


def load(root, manifest):
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        image = PurePosixPath(line.split()[0].lstrip("/"))
        annotation = root_path(root, str(image.with_suffix(".lines.txt")))
        frame = int(image.stem) if image.stem.isdecimal() else None
        yield Record(
            str(image), read_lanes(annotation), str(image.parent), frame, scenario=manifest.stem
        )
