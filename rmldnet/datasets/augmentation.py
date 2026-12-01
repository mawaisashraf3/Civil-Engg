"""Geometry-preserving photometric augmentation and paired synthetic fog."""

import cv2
import numpy as np


def scattering(image, rng):
    h, w = image.shape[:2]
    horizon = rng.uniform(0.25, 0.60)
    depth = np.clip((1 - np.linspace(0, 1, h)[:, None]) / (1 - horizon), 0.1, 1.5)
    field = cv2.resize(rng.uniform(0.8, 1.2, (4, 6)).astype(np.float32), (w, h))
    t = np.maximum(np.exp(-rng.uniform(0.2, 1.7) * depth * field), 0.15).astype(np.float32)
    airlight = rng.uniform(0.68, 1, (1, 1, 3)).astype(np.float32)
    return image * t[..., None] + airlight * (1 - t[..., None]), t, airlight.reshape(3)


def transform(image, clean, lanes, config, rng, train, force_fog):
    """Return transformed inputs with known restoration targets when possible."""
    shape = config.width, config.height
    h, w = image.shape[:2]
    image = cv2.resize(image, shape).astype(np.float32) / 255
    if clean is not None:
        clean = cv2.resize(clean, shape).astype(np.float32) / 255
    scales = np.array([(shape[0] - 1) / max(w - 1, 1), (shape[1] - 1) / max(h - 1, 1)])
    lanes = [np.asarray(lane) * scales for lane in lanes]
    if train and rng.random() < config.flip:
        image = image[:, ::-1].copy()
        if clean is not None:
            clean = clean[:, ::-1].copy()
        for points in lanes:
            points[:, 0] = shape[0] - 1 - points[:, 0]
    if train and rng.random() < config.color:
        gain = rng.uniform(0.75, 1.25, (1, 1, 3)).astype(np.float32)
        bias = rng.uniform(-0.08, 0.08)
        image = np.clip(image * gain + bias, 0, 1)
        if clean is not None:
            clean = np.clip(clean * gain + bias, 0, 1)
    if train and rng.random() < config.blur:
        image = cv2.GaussianBlur(image, (5, 5), rng.uniform(0.5, 1.8))
        if clean is not None:
            clean = cv2.GaussianBlur(clean, (5, 5), rng.uniform(0.5, 1.8))
    t = np.ones(image.shape[:2], dtype=np.float32)
    airlight = np.ones(3, dtype=np.float32)
    synthetic = force_fog or (train and config.name != "foggylane" and rng.random() < config.fog)
    if synthetic and clean is None:
        clean = image
        image, t, airlight = scattering(image, rng)
    else:
        synthetic = False
    return image, clean, lanes, t, airlight, synthetic
