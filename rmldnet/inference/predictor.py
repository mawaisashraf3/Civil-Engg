"""Reusable checkpoint-based inference for still images, batches and video."""

from dataclasses import dataclass, replace
from time import perf_counter

import cv2
import numpy as np
import torch

from ..config import parse_config
from ..datasets.preprocessing import image_tensor
from ..models import build_model
from ..models.layers import resize
from ..models.rmldnet import RMLDNet
from ..runtime import select_device
from ..training.checkpoint import read_checkpoint
from .lanes import Lane, decode
from .tracking import LaneTracker


@dataclass
class Prediction:
    lanes: list[Lane]
    probability: np.ndarray
    enhanced: np.ndarray
    stages_ms: dict
    raw_lanes: list[Lane]


class Predictor:
    def __init__(self, model, config, device="auto", bypass_defog=False):
        self.device = select_device(device)
        self.model = model.to(self.device).eval()
        self.config = config
        self.bypass_defog = bypass_defog

    @classmethod
    def from_checkpoint(cls, path, device="auto", threshold=None, bypass_defog=False):
        payload = read_checkpoint(path)
        config = parse_config(payload["config"])
        model = build_model(replace(config.model, pretrained=False))
        model.load_state_dict(payload["model"])
        if threshold is not None:
            config = replace(config, inference=replace(config.inference, threshold=threshold))
        return cls(model, config, device, bypass_defog)

    def new_tracker(self):
        return LaneTracker(self.config.inference)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict_batch(self, images, *, split_timing=False):
        if not images:
            return []
        start = perf_counter()
        shape = self.config.data.width, self.config.data.height
        tensors = []
        for image in images:
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError("Predictor expects uint8 RGB images")
            tensors.append(image_tensor(cv2.resize(image, shape).astype(np.float32) / 255))
        batch = torch.stack(tensors).to(self.device)
        self.sync()
        pre = perf_counter()
        if split_timing and isinstance(self.model, RMLDNet):
            restored = self.model.restore(batch, self.bypass_defog)
            self.sync()
            restoration_end = perf_counter()
            outputs = self.model.detect(restored)
        else:
            restoration_end = pre
            outputs = self.model(batch, bypass_defog=self.bypass_defog)
        self.sync()
        forward = perf_counter()
        results = []
        target = self.config.data.height // 4, self.config.data.width // 4
        maps = {
            name: resize(outputs[name], target)
            for name in ("logits", "embeddings", "center_logits")
        }
        for index, image in enumerate(images):
            decode_start = perf_counter()
            lanes, probability = decode(
                maps["logits"][index],
                maps["embeddings"][index],
                maps["center_logits"][index],
                self.config.inference,
            )
            render_shape = image.shape[1], image.shape[0]
            probability = cv2.resize(probability, render_shape)
            enhanced = outputs["enhanced"][index].float().permute(1, 2, 0).cpu().numpy()
            enhanced = cv2.resize(np.rint(enhanced.clip(0, 1) * 255).astype(np.uint8), render_shape)
            stages = {
                "preprocess": (pre - start) * 1000 / len(images),
                "defog": (restoration_end - pre) * 1000 / len(images),
                "model": (forward - restoration_end) * 1000 / len(images),
                "decode": (perf_counter() - decode_start) * 1000,
                "tracking": 0.0,
            }
            results.append(Prediction(lanes, probability, enhanced, stages, lanes))
        return results

    def predict(self, image, *, tracker=None, timestamp=None, split_timing=False):
        prediction = self.predict_batch([image], split_timing=split_timing)[0]
        if tracker is not None:
            if timestamp is None:
                raise ValueError("Temporal inference requires a timestamp")
            start = perf_counter()
            prediction.lanes = tracker.step(prediction.raw_lanes, timestamp)
            prediction.stages_ms["tracking"] = (perf_counter() - start) * 1000
        return prediction
