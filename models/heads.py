"""Projection layers with the parameter names and initialization order of the DINO runs."""

from torch import nn
from torch.nn import functional as F


def projection(width):
    return nn.Sequential(
        nn.Linear(width, 2048),
        nn.GELU(),
        nn.Linear(2048, 2048),
        nn.GELU(),
        nn.Linear(2048, 256),
        nn.BatchNorm1d(256),
        nn.GELU(),
    )


def init_linear(layer):
    if isinstance(layer, nn.Linear):
        nn.init.trunc_normal_(layer.weight, std=0.02)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class HashHead(nn.Module):
    def __init__(self, width, bits):
        super().__init__()
        self.mlp = projection(width)
        self.hash = nn.Linear(256, bits, bias=False)
        self.variance = nn.Linear(256, bits, bias=False)
        self.bn_h = nn.BatchNorm1d(bits)
        self.bn_v = nn.BatchNorm1d(bits)
        self.apply(init_linear)

    def forward(self, features):
        z = self.mlp(features)
        return self.bn_h(self.hash(z)), self.bn_v(self.variance(z))


class OVAHead(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.mlp = projection(width)
        self.mlp.apply(init_linear)
        # Keep the original weight_g / weight_v checkpoint format.
        self.classifier = nn.utils.weight_norm(nn.Linear(256, classes, bias=False))
        self.classifier.weight_g.requires_grad_(False).fill_(1)

    def forward(self, features):
        z = self.mlp(features)
        return z, self.classifier(F.normalize(z, dim=-1))
