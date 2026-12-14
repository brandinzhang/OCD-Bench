"""Prototype-guided feature learning and Hamming-ball discovery."""

from math import comb
import torch
from torch import nn
from torch.nn import functional as F
from methods.base import OCDMethod
from models.heads import init_linear, projection


def separation(length, old_classes):
    """Find the first Hamming ball covering the required fraction of code space."""
    volume = 0
    for radius in range(length + 1):
        volume += comb(length, radius)
        if volume * old_classes >= 2**length:
            return radius + 1
    raise ValueError("invalid code size")


class Method(OCDMethod):
    def __init__(self, cfg, manifest):
        super().__init__(cfg, manifest)
        counts = torch.bincount(
            torch.tensor([manifest["samples"][i][1] for i in manifest["support_sample_ids"]])
        )
        if len(counts) != self.known or counts.min() == 0:
            raise ValueError("Every known class needs at least one support sample")
        self.n_proto = min(cfg["num_prototypes"], int(counts.min()))
        self.distance = separation(cfg["hash_bits"], self.known)
        self.add_on = nn.Sequential(nn.Linear(self.encoder.width, 768), nn.GELU())
        nn.init.trunc_normal_(self.add_on[0].weight, std=0.02)
        nn.init.zeros_(self.add_on[0].bias)
        self.prototypes = nn.Parameter(torch.rand(self.known, self.n_proto, 768))
        self.hash_head = nn.Sequential(
            *projection(768), nn.Linear(256, cfg["hash_bits"], bias=False)
        )
        self.hash_head.apply(init_linear)
        labels = torch.arange(self.known).repeat_interleave(self.n_proto)
        connection = torch.where(torch.arange(self.known)[:, None] == labels, 1.0, -0.5)
        self.register_buffer("connection", connection)

    def configure_optimizer(self):
        return torch.optim.AdamW(
            [
                dict(params=self.encoder.parameters(), lr=self.cfg["backbone_lr"]),
                dict(
                    params=list(self.add_on.parameters())
                    + list(self.hash_head.parameters())
                    + [self.prototypes],
                    lr=self.cfg["head_lr"],
                ),
            ],
            weight_decay=self.cfg["weight_decay"],
        )

    def train_step(self, batch):
        views, y = batch
        features = self.add_on(self.encoder(views[0])).float()
        codes = self.hash_head(features).float()
        prototypes = self.prototypes.flatten(0, 1)
        distance = torch.cdist(F.normalize(features), F.normalize(prototypes)).float()
        activation = torch.log((distance + 1) / (distance + 1e-4))
        activation = activation * torch.bernoulli(torch.full_like(activation, 0.9))
        logits = activation @ self.connection.T
        centers = self.hash_head(self.prototypes.mean(1)).float()
        smooth = torch.tanh(3 * centers)
        pair_dist = 0.5 * (self.cfg["hash_bits"] * 0.95 - smooth @ smooth.T)
        offdiag = ~torch.eye(self.known, device=y.device, dtype=torch.bool)
        sep = (F.relu(self.distance - pair_dist) * offdiag).sum(1).mean()
        quant = (1 - smooth.abs()).mean()
        feat = F.cross_entropy(F.normalize(codes) @ F.normalize(centers).T, y)
        proto = F.cross_entropy(logits, y)
        return proto + self.cfg["alpha"] * (sep + quant) + self.cfg["beta"] * feat, dict(
            prototype=proto, separation=sep, quantization=quant, feature=feat
        )

    def initialize(self, loader):
        self.online = self.hash_head(self.prototypes.mean(1)) > 0

    def predict(self, sample):
        self.code = self.hash_head(self.add_on(self.encoder(sample))) > 0
        distances = (self.online != self.code).sum(1)
        value, index = distances.min(0)
        return int(index) if int(value) <= max(1, self.distance // 2) else len(self.online)

    def update(self, sample, prediction):
        if prediction == len(self.online):
            self.online = torch.cat((self.online, self.code))
