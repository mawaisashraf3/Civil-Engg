"""Deterministic artificial scenes for installation and pipeline verification."""

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from .config import Config, DataConfig, ModelConfig, TrainingConfig
from .datasets.records import Record, write_records
from .inference.media import encode_png


def road_scene(seed, frame, shape):
    rng = np.random.default_rng(seed * 1000 + frame)
    h, w = shape
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[: h // 3] = (81, 125, 147)
    image[h // 3 :] = (53, 56, 61)
    x_center = w * (0.48 + 0.01 * frame)
    lanes = []
    y = np.linspace(h * 0.33, h - 1, 17)
    q = (y - h / 3) / h
    for sign in (-1, 1):
        x = x_center + sign * w * (0.045 + 0.5 * q) + w * seed * 0.001 * q**2
        points = np.column_stack((x, y))
        lanes.append(points.tolist())
        color = (247, 208, 66) if sign < 0 else (240, 240, 226)
        cv2.polylines(image, [np.rint(points).astype(np.int32)], False, color, 3, cv2.LINE_AA)
    image = np.clip(image.astype(np.int16) + rng.integers(-7, 8, image.shape), 0, 255).astype(
        np.uint8
    )
    return image, lanes


def make_fixture(directory, frames=4):
    if frames < 2:
        raise ValueError("Use two or more frames per artificial clip")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for index, split in enumerate(("train", "val", "test"), 1):
        folder = directory / split
        folder.mkdir(exist_ok=True)
        records = []
        for frame in range(frames):
            image, lanes = road_scene(index, frame, (64, 96))
            path = folder / f"{frame:03d}.png"
            path.write_bytes(encode_png(image))
            records.append(
                Record(
                    path.relative_to(directory).as_posix(),
                    lanes,
                    split,
                    frame,
                    frame / 20,
                    "synthetic-road",
                    f"fixture-{split}",
                )
            )
        manifest = directory / f"{split}.jsonl"
        write_records(records, manifest)
        manifests[split] = str(manifest)
    config = Config(
        ModelConfig(backbone="compact", width=16),
        DataConfig("canonical", str(directory), manifests, 64, 96, 5, fog=0.5),
        TrainingConfig(epochs=20, batch_size=2, output=str(directory / "run"), lr=0.001),
    )
    path = directory / "fixture.yaml"
    path.write_text(yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf8")
    return path
