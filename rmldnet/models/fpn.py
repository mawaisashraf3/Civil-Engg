"""Top-down feature pyramid and optional visibility-dependent level weighting."""

import torch
from torch import nn

from .layers import conv, resize


class PyramidDecoder(nn.Module):
    def __init__(self, channels, width, multiscale, visibility):
        super().__init__()
        self.multiscale = multiscale
        if multiscale:
            self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
            self.refine = nn.ModuleList(conv(width, width) for _ in channels)
            self.weighting = nn.Conv2d(1, len(channels), 1) if visibility else None
            if self.weighting is not None:
                nn.init.zeros_(self.weighting.weight)
                nn.init.zeros_(self.weighting.bias)
            self.output = conv(width * len(channels), width, 1)
        else:
            self.output = conv(channels[-1], width, 1)

    def forward(self, levels, transmission=None):
        shape = levels[0].shape[-2:]
        if not self.multiscale:
            return resize(self.output(levels[-1]), shape)
        lateral = [layer(level) for layer, level in zip(self.lateral, levels)]
        for index in range(len(lateral) - 2, -1, -1):
            lateral[index] = lateral[index] + resize(lateral[index + 1], lateral[index].shape[-2:])
        fused = [resize(layer(item), shape) for layer, item in zip(self.refine, lateral)]
        if self.weighting is not None and transmission is not None:
            weights = self.weighting(1 - resize(transmission, shape)).softmax(dim=1) * len(fused)
            fused = [item * weights[:, index : index + 1] for index, item in enumerate(fused)]
        return self.output(torch.cat(fused, dim=1))
