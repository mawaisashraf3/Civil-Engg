"""RMLDNet differentiable frame model. Sequence tracking follows decoding."""

import torch
from torch import nn
from torch.nn import functional as F

from .defog import Defogger
from .fpn import PyramidDecoder
from .head import LaneHead
from .swin_encoder import SwinEncoder


class RMLDNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.defogger = Defogger() if config.defog else None
        self.encoder = SwinEncoder(config.backbone, config.pretrained)
        self.decoder = PyramidDecoder(
            self.encoder.channels,
            config.width,
            config.fpn,
            config.defog and config.visibility_fusion,
        )
        self.head = LaneHead(config.width, config.embedding_dim)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def restore(self, images, bypass_defog=False):
        if self.defogger is not None and not bypass_defog:
            return self.defogger(images)
        return {"enhanced": images}

    def detect(self, enhanced):
        normalized = (enhanced["enhanced"] - self.mean) / self.std
        height, width = normalized.shape[-2:]
        if height % 4 or width % 4:
            normalized = F.pad(normalized, (0, -width % 4, 0, -height % 4))
        features = self.encoder(normalized)
        outputs = self.head(self.decoder(features, enhanced.get("transmission")))
        return {**outputs, **enhanced}

    def forward(self, images, *, defog_only=False, bypass_defog=False):
        enhanced = self.restore(images, bypass_defog)
        if defog_only:
            if "transmission" not in enhanced:
                raise ValueError("Defog-only training requires the defog module")
            return enhanced
        return self.detect(enhanced)
