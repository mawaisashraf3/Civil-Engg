"""Expose four resolutions of the torchvision Swin architecture."""

from torch import nn
from torchvision.models import Swin_B_Weights, Swin_T_Weights, swin_b, swin_t
from torchvision.models.swin_transformer import SwinTransformer


class SwinEncoder(nn.Module):
    def __init__(self, variant, pretrained):
        super().__init__()
        if variant == "swin_b":
            network = swin_b(weights=Swin_B_Weights.DEFAULT if pretrained else None)
            self.channels = (128, 256, 512, 1024)
        elif variant == "swin_t":
            network = swin_t(weights=Swin_T_Weights.DEFAULT if pretrained else None)
            self.channels = (96, 192, 384, 768)
        else:
            if pretrained:
                raise ValueError("The compact Swin configuration has no pretrained weights")
            network = SwinTransformer(
                patch_size=[4, 4],
                embed_dim=16,
                depths=[2, 2, 2, 2],
                num_heads=[2, 4, 8, 16],
                window_size=[4, 4],
                stochastic_depth_prob=0.0,
            )
            self.channels = (16, 32, 64, 128)
        self.features = network.features
        self.final_norm = network.norm

    def forward(self, image):
        levels = []
        for index, stage in enumerate(self.features):
            image = stage(image)
            if index in (1, 3, 5, 7):
                tokens = self.final_norm(image) if index == 7 else image
                levels.append(tokens.permute(0, 3, 1, 2).contiguous())
        return levels
