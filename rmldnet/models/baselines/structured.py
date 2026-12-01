"""Row classification, anchor pooling, dynamic kernels, and cross-layer refinement."""

import torch
from torch import nn

from ..fpn import PyramidDecoder
from ..head import LaneHead
from ..layers import conv, resize


def rasterize_rows(coordinates, presence, width, rows=None, sigma=1.25):
    """Convert differentiable lane coordinates to foreground feature priors."""
    grid = torch.linspace(0, 1, width, device=coordinates.device, dtype=coordinates.dtype)
    distance = (coordinates.unsqueeze(-1) - grid) * max(width - 1, 1)
    masks = (-0.5 * (distance / sigma).square()).exp() * presence.unsqueeze(-1)
    if rows is not None:
        masks = resize(masks, (rows, width))
    return masks


class PyramidEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Sequential(conv(3, width, stride=2), conv(width, width, stride=2))
        self.stages = nn.ModuleList(
            nn.Sequential(conv(width, width, stride=2), conv(width, width)) for _ in range(2)
        )

    def forward(self, image):
        levels = [self.stem(image)]
        for stage in self.stages:
            levels.append(stage(levels[-1]))
        return levels


class StructuredDetector(nn.Module):
    def __init__(self, config, proposals=8):
        super().__init__()
        width = config.width
        self.proposals = proposals
        self.encoder = PyramidEncoder(width)
        self.mix = conv(width + proposals, width, 1)
        self.head = LaneHead(width, config.embedding_dim)

    def finish(self, image, features, prior, **auxiliary):
        features = self.mix(torch.cat((features, prior), dim=1))
        return {**self.head(features), **auxiliary, "enhanced": image}


class UFLD(StructuredDetector):
    def __init__(self, config):
        super().__init__(config)
        width = config.width
        self.rows, self.bins = 16, 32
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(16 * width, 128),
            nn.GELU(),
            nn.Linear(128, self.proposals * self.rows * (self.bins + 1)),
        )

    def forward(self, image, **kwargs):
        first, _, last = self.encoder(image)
        logits = self.classifier(last).reshape(-1, self.proposals, self.rows, self.bins + 1)
        distribution = logits.softmax(dim=-1)
        bins = torch.linspace(0, 1, self.bins, device=image.device, dtype=distribution.dtype)
        support = 1 - distribution[..., -1]
        x = (distribution[..., :-1] * bins).sum(-1) / support.clamp_min(1e-6)
        prior = rasterize_rows(x, support, first.shape[-1], first.shape[-2])
        return self.finish(image, first, prior, row_logits=logits, lane_priors=prior)


def sample_curves(features, coordinates):
    batch, channels, height, width = features.shape
    proposals, count = coordinates.shape[-2:]
    horizontal = coordinates * (width - 1)
    vertical = torch.linspace(0, height - 1, count, device=features.device, dtype=coordinates.dtype)
    x0, y0 = horizontal.long(), vertical.long()
    x1, y1 = (x0 + 1).clamp_max(width - 1), (y0 + 1).clamp_max(height - 1)
    horizontal_weight = (horizontal - x0).to(features.dtype).unsqueeze(1)
    vertical_weight = (vertical - y0).to(features.dtype)
    flattened = features.flatten(2)

    def gather(x, y):
        index = (y * width + x).reshape(batch, 1, proposals * count)
        values = flattened.gather(2, index.expand(-1, channels, -1))
        return values.reshape(batch, channels, proposals, count)

    top = torch.lerp(gather(x0, y0), gather(x1, y0), horizontal_weight)
    bottom = torch.lerp(gather(x0, y1), gather(x1, y1), horizontal_weight)
    return torch.lerp(top, bottom, vertical_weight).transpose(1, 2)


class AnchorDetector(StructuredDetector):
    def __init__(self, config):
        super().__init__(config)
        positions = torch.linspace(0.07, 0.93, self.proposals)
        vertical = torch.linspace(0, 1, 16)
        anchors = 0.5 + (positions[:, None] - 0.5) * (0.3 + 0.7 * vertical)
        self.register_buffer("anchors", anchors)
        self.offset = nn.Linear(config.width, 16)
        self.presence = nn.Linear(config.width, 16)

    def project(self, image, first, context, anchors):
        x = (anchors + 0.25 * self.offset(context).tanh()).clamp(0, 1)
        presence = self.presence(context).sigmoid()
        prior = rasterize_rows(x, presence, first.shape[-1], first.shape[-2])
        return self.finish(image, first, prior, lane_priors=prior)


class LaneATT(AnchorDetector):
    def __init__(self, config):
        super().__init__(config)
        width = config.width
        self.attend = nn.MultiheadAttention(width, 4 if width % 4 == 0 else 1, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, image, **kwargs):
        first, _, last = self.encoder(image)
        anchors = self.anchors.expand(image.shape[0], -1, -1)
        pooled = sample_curves(last, anchors).mean(dim=-1)
        mask = torch.eye(self.proposals, dtype=torch.bool, device=image.device)
        context, _ = self.attend(pooled, pooled, pooled, attn_mask=mask, need_weights=False)
        return self.project(image, first, self.norm(context + pooled), anchors)


class CLRNet(AnchorDetector):
    def __init__(self, config):
        super().__init__(config)
        width = config.width
        self.refine = nn.ModuleList(nn.GRUCell(width, width) for _ in range(3))

    def forward(self, image, **kwargs):
        levels = self.encoder(image)
        x = self.anchors.expand(image.shape[0], -1, -1)
        shape = (image.shape[0], self.proposals, levels[0].shape[1])
        state = levels[0].new_zeros(shape)
        for features, update in zip(reversed(levels), self.refine):
            pooled = sample_curves(features, x).mean(dim=-1)
            state = update(pooled.flatten(0, 1), state.flatten(0, 1)).reshape(shape)
            x = (x + 0.12 * self.offset(state).tanh()).clamp(0, 1)
        return self.project(image, levels[0], state, x)


class CondLaneNet(StructuredDetector):
    def __init__(self, config):
        super().__init__(config)
        width = config.width
        self.pyramid = PyramidDecoder((width,) * 3, width, True, False)
        self.seeds = nn.Conv2d(width, self.proposals, 1)
        self.kernel = nn.Linear(width, width + 1)

    def forward(self, image, **kwargs):
        features = self.pyramid(self.encoder(image))
        seeds = self.seeds(features)
        attention = seeds.flatten(2).softmax(dim=-1)
        pooled = attention @ features.flatten(2).transpose(1, 2)
        kernel = self.kernel(pooled)
        masks = torch.einsum("bpc,bchw->bphw", kernel[..., :-1], features)
        masks = masks + kernel[..., -1, None, None]
        prior = masks.sigmoid()
        return self.finish(image, features, prior, lane_priors=prior)
