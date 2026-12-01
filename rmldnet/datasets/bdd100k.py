"""BDD100K lane objects in Scalabel JSON, including cubic segments."""

import json

import numpy as np

from .records import Record


def polyline(vertices, types=None):
    if not types:
        return vertices
    if len(types) != len(vertices):
        raise ValueError("Scalabel vertex types and positions differ in length")
    if all(kind == "L" for kind in types):
        return vertices
    types = list(types)
    output = [vertices[0]]
    index = 1
    while index < len(vertices):
        if types[index] == "L":
            output.append(vertices[index])
            index += 1
            continue
        if types[index : index + 3] not in (["C", "C", "C"], ["C", "C", "L"]):
            raise ValueError(f"Unsupported Scalabel curve sequence: {types}")
        p0, p1, p2, p3 = np.asarray([output[-1], *vertices[index : index + 3]])
        t = np.linspace(0, 1, 13)[1:, None]
        s = 1 - t
        output.extend(s**3 * p0 + 3 * s**2 * t * p1 + 3 * s * t**2 * p2 + t**3 * p3)
        index += 3
    return output


def load(root, manifest):
    payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
    prefix = payload.get("image_prefix", "") if isinstance(payload, dict) else ""
    frames = payload["frames"] if isinstance(payload, dict) else payload
    for item in frames:
        filename = item["name"]
        image = f"{prefix.rstrip('/')}/{filename}" if prefix else filename
        group = item.get("videoName") or item.get("group") or filename
        lanes = []
        if "labels" not in item:
            raise ValueError(f"BDD100K frame has no annotation list: {filename}")
        for label in item["labels"]:
            if label.get("category") not in {"lane", "lane marking", "laneMarking"}:
                continue
            for geometry in label.get("poly2d", []):
                lanes.append(polyline(geometry["vertices"], geometry.get("types")))
        attributes = item.get("attributes", {})
        yield Record(
            image,
            lanes,
            group,
            item.get("frameIndex"),
            item.get("timestamp_seconds"),
            attributes.get("weather", "unspecified"),
            item.get("source"),
        )
