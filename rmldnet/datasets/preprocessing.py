"""Lane rasterization, image decoding, and PyTorch batch construction."""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augmentation import transform
from .records import root_path


def read_rgb(path):
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rasterize(lanes, shape, line_width):
    instances = np.zeros(shape, dtype=np.int32)
    centers = np.zeros(shape, dtype=np.uint8)
    for index, lane in enumerate(lanes, 1):
        points = np.clip(np.rint(lane), -1e6, 1e6).astype(np.int32)
        cv2.polylines(instances, [points], False, index, thickness=line_width)
        cv2.polylines(centers, [points], False, 1, thickness=max(1, line_width // 3))
    return instances, centers


def image_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32))


class LaneDataset(Dataset):
    def __init__(self, records, config, *, train=False, seed=42, force_fog=False):
        self.records = tuple(records)
        self.config = config
        self.train = train
        self.seed = seed
        self.epoch = 0
        self.force_fog = force_fog

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = read_rgb(root_path(self.config.root, record.image))
        clean = read_rgb(root_path(self.config.root, record.clean)) if record.clean else None
        if clean is not None and clean.shape != image.shape:
            raise ValueError(f"Paired restoration images must align: {record.image}")
        rng = np.random.default_rng([self.seed, self.epoch, index])
        image, clean, lanes, t, airlight, synthetic = transform(
            image, clean, record.lanes, self.config, rng, self.train, self.force_fog
        )
        instances, centers = rasterize(lanes, image.shape[:2], self.config.line_width)
        return {
            "image": image_tensor(image),
            "instances": torch.from_numpy(instances),
            "center": torch.from_numpy(centers),
            "clean": image_tensor(image if clean is None else clean),
            "paired": torch.tensor(clean is not None),
            "synthetic": torch.tensor(synthetic),
            "transmission": torch.from_numpy(t[None]),
            "airlight": torch.from_numpy(airlight[:, None, None]),
            "record": record,
        }


def collate(items):
    return {
        name: [item[name] for item in items]
        if name == "record"
        else torch.stack([item[name] for item in items])
        for name in items[0]
    }
