"""Predict lane foreground, centerline and instance embedding fields."""

from torch import nn

from .layers import separable


class LaneHead(nn.Module):
    def __init__(self, width, embedding_dim):
        super().__init__()
        self.refine = separable(width)
        self.foreground = nn.Conv2d(width, 1, 1)
        self.centerline = nn.Conv2d(width, 1, 1)
        self.embedding = nn.Conv2d(width, embedding_dim, 1)
        nn.init.constant_(self.foreground.bias, -2.0)
        nn.init.constant_(self.centerline.bias, -2.0)

    def forward(self, features):
        features = self.refine(features)
        return {
            "logits": self.foreground(features),
            "center_logits": self.centerline(features),
            "embeddings": self.embedding(features),
        }
