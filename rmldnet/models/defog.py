"""Differentiable atmospheric scattering and confidence-weighted restoration."""

import torch
from torch import nn

from .layers import conv, resize, separable


class Defogger(nn.Module):
    def __init__(self, width=24, minimum_transmission=0.15):
        super().__init__()
        self.minimum_transmission = minimum_transmission
        self.estimator = nn.Sequential(
            conv(3, width, stride=2),
            conv(width, width, stride=2),
            separable(width),
            separable(width),
        )
        self.transmission = nn.Conv2d(width, 1, 1)
        self.airlight = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, 3, 1))
        self.confidence = nn.Conv2d(width, 1, 1)
        nn.init.constant_(self.transmission.bias, 2.0)
        nn.init.constant_(self.confidence.bias, -1.0)

    def forward(self, image):
        features = self.estimator(image)
        shape = image.shape[-2:]
        lower = self.minimum_transmission
        transmission = lower + (1 - lower) * resize(self.transmission(features), shape).sigmoid()
        airlight = self.airlight(features).sigmoid()
        gate = resize(self.confidence(features), shape).sigmoid()
        recovered = ((image - airlight) / transmission + airlight).clamp(0, 1)
        return {
            "enhanced": torch.lerp(image, recovered, gate),
            "recovered": recovered,
            "transmission": transmission,
            "airlight": airlight,
            "fog_gate": gate,
        }
