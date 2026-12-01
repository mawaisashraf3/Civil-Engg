"""Convolution and interpolation primitives used in the detector."""

import torch
from torch import nn
from torch.nn import functional as F


def resize(tensor, shape):
    if tensor.shape[-2:] == tuple(shape):
        return tensor
    if tensor.is_cuda and tensor.requires_grad and torch.are_deterministic_algorithms_enabled():
        # CUDA interpolate backward can be nondeterministic. Index-select has
        # a deterministic gradient implementation when deterministic mode is on.
        for axis, output in zip((-2, -1), shape):
            length = tensor.shape[axis]
            coordinates = (
                (torch.arange(output, device=tensor.device) + 0.5) * (length / output) - 0.5
            ).clamp(0, length - 1)
            lower = coordinates.long()
            upper = (lower + 1).clamp_max(length - 1)
            weight = (coordinates - lower).to(tensor.dtype)
            if axis == -2:
                weight = weight[:, None]
            tensor = torch.lerp(
                tensor.index_select(axis, lower), tensor.index_select(axis, upper), weight
            )
        return tensor
    return F.interpolate(tensor, size=shape, mode="bilinear", align_corners=False)


def conv(channels_in, channels_out, kernel=3, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(
            channels_in, channels_out, kernel, stride, kernel // 2, groups=groups, bias=False
        ),
        nn.GroupNorm(
            next(g for g in (8, 4, 2, 1) if channels_out % g == 0 and channels_out // g >= 2),
            channels_out,
        ),
        nn.SiLU(inplace=True),
    )


def separable(channels):
    return nn.Sequential(conv(channels, channels, groups=channels), conv(channels, channels, 1))
