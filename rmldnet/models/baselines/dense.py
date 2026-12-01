"""Dense lane baselines using the same instance head as RMLDNet."""

import torch
from torch import nn
from torch.nn import functional as F

from ..head import LaneHead
from ..layers import conv, resize


class UNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.down = nn.ModuleList(
            nn.Sequential(conv(a, b), conv(b, b))
            for a, b in (
                (3, width),
                (width, 2 * width),
                (2 * width, 4 * width),
                (4 * width, 8 * width),
            )
        )
        self.up = nn.ModuleList(
            nn.Sequential(conv(a + b, b), conv(b, b))
            for a, b in ((8 * width, 4 * width), (4 * width, 2 * width), (2 * width, width))
        )
        self.head = LaneHead(width, config.embedding_dim)

    def forward(self, image, **kwargs):
        levels = []
        x = image
        for block in self.down:
            x = block(F.avg_pool2d(x, 2))
            levels.append(x)
        for block, skip in zip(self.up, reversed(levels[:-1])):
            x = block(torch.cat((resize(x, skip.shape[-2:]), skip), dim=1))
        return {**self.head(x), "enhanced": image}


class SpatialPropagation(nn.Module):
    """Propagate a learned residual from the previous spatial slice."""

    def __init__(self, width, kernel=9):
        super().__init__()
        self.messages = nn.ModuleList(
            nn.Conv1d(width, width, kernel, padding=kernel // 2) for _ in range(4)
        )

    def forward(self, x):
        for index, layer in enumerate(self.messages):
            axis = 2 if index < 2 else 3
            parts = list(x.unbind(dim=axis))
            if index % 2:
                parts.reverse()
            updated = [parts[0]]
            for part in parts[1:]:
                updated.append(part + F.relu(layer(updated[-1])))
            if index % 2:
                updated.reverse()
            x = torch.stack(updated, dim=axis)
        return x


class SCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.encoder = nn.Sequential(
            conv(3, width, stride=2), conv(width, width, stride=2), conv(width, width, stride=2)
        )
        self.propagation = SpatialPropagation(width)
        self.head = LaneHead(width, config.embedding_dim)

    def forward(self, image, **kwargs):
        return {**self.head(self.propagation(self.encoder(image))), "enhanced": image}


class SCL(nn.Module):
    """Local structural-consistency lane comparator with row and column context.

    The manuscript does not provide an identifiable SCL citation. This comparator
    must be reported under its local implementation name.
    """

    def __init__(self, config):
        super().__init__()
        width = config.width
        self.encoder = nn.Sequential(conv(3, width, stride=2), conv(width, width, stride=2))
        self.vertical = nn.Conv2d(width, width, (9, 1), padding=(4, 0), groups=width)
        self.horizontal = nn.Conv2d(width, width, (1, 9), padding=(0, 4), groups=width)
        self.context = conv(3 * width, width, 1)
        self.head = LaneHead(width, config.embedding_dim)

    def forward(self, image, **kwargs):
        x = self.encoder(image)
        x = self.context(torch.cat((x, self.vertical(x), self.horizontal(x)), dim=1))
        out = self.head(x)
        probability = out["logits"].sigmoid()
        out["structure"] = (
            (probability[..., 2:, :] - 2 * probability[..., 1:-1, :] + probability[..., :-2, :])
            .abs()
            .mean()
        )
        return {**out, "enhanced": image}
