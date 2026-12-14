"""Sign and magnitude disentanglement with support-named hash codes."""

import numpy as np
import torch
from torch.nn import functional as F

from evaluation.hungarian import assignment
from methods.base import OCDMethod, supcon
from models.heads import HashHead


class Method(OCDMethod):
    def __init__(self, cfg, manifest):
        super().__init__(cfg, manifest)
        self.head = HashHead(self.encoder.width, cfg["hash_bits"])

    def branches(self, x):
        signs, raw = self.head(self.encoder(x))
        tau = self.cfg["smooth_tau"]
        sign = torch.tanh(signs.float() * tau)
        raw = raw.float()
        # Continuous extension of v / tanh(tau v) at zero.
        near_zero = raw.abs() < 1e-5
        denominator = torch.where(near_zero, torch.ones_like(raw), torch.tanh(raw * tau))
        magnitude = torch.where(near_zero, 1 / tau + tau * raw.square() / 3, raw / denominator)
        return sign, sign * magnitude

    def train_step(self, batch):
        views, y = batch
        sign, embedding = self.branches(torch.cat(views))
        con = supcon(F.normalize(embedding).chunk(2), y)
        reg = (1 - sign.abs()).mean()
        return con + self.cfg["reg_weight"] * reg, dict(supcon=con, magnitude=reg)

    def codes(self, x):
        sign, _ = self.branches(x)
        weights = 2 ** torch.arange(sign.shape[-1], device=sign.device)
        return ((sign > 0).long() * weights).sum(-1)

    def initialize(self, loader):
        codes, labels = self.collect(loader, self.codes)
        # Bind known identities once from labelled support counts.
        unique, indices = np.unique(codes.long().cpu().numpy(), return_inverse=True)
        counts = np.zeros((len(unique), self.known), dtype=int)
        np.add.at(counts, (indices, labels.cpu().numpy()), 1)
        row, col = assignment(counts)
        self.online = {int(unique[i]): int(j) for i, j in zip(row, col) if counts[i, j]}
        self.next_cluster = self.known

    def predict(self, sample):
        self.code = int(self.codes(sample).item())
        return self.online.get(self.code, self.next_cluster)

    def update(self, sample, prediction):
        if self.code not in self.online:
            self.online[self.code] = prediction
            self.next_cluster += 1
