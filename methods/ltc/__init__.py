"""Visual-only LTC with MKEE, dual margins, AutoTau and dynamic prototypes."""

import torch
from torch import nn
from torch.nn import functional as F
from methods.base import OCDMethod, means, supcon
from models.backbones import official


class PrototypeLayer(nn.Module):
    """Scaled cosine classifier for offline training."""

    def __init__(self, classes, width):
        super().__init__()
        self.proto_u = nn.Parameter(torch.randn(classes, width))
        self.scale = nn.Parameter(torch.tensor(20.0))

    def forward(self, features):
        return self.scale * (F.normalize(features, dim=-1) @ F.normalize(self.proto_u, dim=-1).T)


class Method(OCDMethod):
    def __init__(self, cfg, manifest):
        super().__init__(cfg, manifest)
        self.proto = PrototypeLayer(self.known, self.encoder.width)
        self.register_buffer("tau", torch.tensor(cfg["initial_tau"]))
        self.generator = None

    def encode(self, x):
        return F.normalize(self.encoder(x).float())

    def forward(self, x):
        # The pinned MKEE generator expects both fields.
        visual = self.encode(x)
        return {"v": visual, "logits": self.proto(visual)}

    def start_epoch(self):
        self.sums = torch.zeros_like(self.proto.proto_u)
        self.counts = torch.zeros(self.known, device=self.device)
        self.generator = official("ltc", "mkee.py").MKEEGenerator(
            self,
            alpha=0.4,
            eps=self.cfg["mkee_epsilon"],
            sigma=self.cfg["mkee_sigma"],
            lam1=self.cfg["mkee_density_weight"],
            sigma_mult=1.0,
            device=str(self.device),
        )

    def train_step(self, batch):
        (x1, x2), y = batch
        f1, f2 = self.encode(x1), self.encode(x2)
        ce = F.cross_entropy(self.proto(f1).float(), y)
        con = supcon([f1, f2], y)
        centers = torch.where(
            (self.counts > 0)[:, None],
            F.normalize(self.sums),
            F.normalize(self.proto.proto_u.detach()),
        )
        pos = (f1 @ centers.T).float().max(1).values
        mpos, mneg = self.cfg["positive_margin"], self.cfg["negative_margin"]
        tau = self.tau.item()
        margin = F.relu(tau + mpos - pos).mean()
        if self.epoch > self.cfg["mkee_warmup_epochs"] and torch.rand(()).item() < 0.2:
            # The generator differentiates its entropy-density objective with respect to pixels.
            with torch.autocast(self.device.type, enabled=False):
                ood = self.generator.generate(x1.detach().float(), feats_ref=f1.detach().float())
            neg = (self.encode(ood) @ centers.T).float().max(1).values
            margin = margin + F.relu(neg - (tau - mneg)).mean()
            target = (
                (
                    torch.quantile(pos.detach(), 0.2)
                    - mpos
                    + torch.quantile(neg.detach(), 0.8)
                    + mneg
                )
                / 2
            ).clamp(-1, 1)
            self.tau.lerp_(target, self.cfg["autotau_beta"])
        with torch.no_grad():
            self.sums.index_add_(0, y, f1.detach())
            self.counts.index_add_(0, y, torch.ones_like(y, dtype=torch.float32))
        return ce + self.cfg["contrastive_weight"] * con + self.cfg["margin_weight"] * margin, dict(
            ce=ce, supcon=con, margin=margin
        )

    def initialize(self, loader):
        features, labels = self.collect(loader, self.encode)
        self.online = F.normalize(means(features, labels, self.known))
        self.identities = list(range(self.known))
        self.weights = torch.ones(self.known, device=self.device)
        self.next_id = self.known
        self.steps = 0

    def predict(self, sample):
        self.point = self.encode(sample).flatten().float()
        similarity, idx = (self.online @ self.point).max(0)
        return self.next_id if similarity < self.tau else self.identities[int(idx)]

    def update(self, sample, prediction):
        if prediction == self.next_id:
            self.online = torch.cat((self.online, self.point[None]))
            self.weights = torch.cat((self.weights, self.weights.new_ones(1)))
            self.identities.append(self.next_id)
            self.next_id += 1
        self.steps += 1
        if self.steps % 1000 == 0 and len(self.identities) > self.known + 1:
            self.merge()

    def merge(self):
        # Upstream mutual nearest-neighbour pairs are disjoint. Retain the first ID permanently.
        features = F.normalize(self.online[self.known :])
        neighbours = []
        for start in range(0, len(features), 2048):
            affinity = features[start : start + 2048] @ features.T
            row = torch.arange(len(affinity), device=self.device)
            affinity[row, row + start] = -torch.inf
            score, other = affinity.max(1)
            neighbours.extend(zip(other.tolist(), score.tolist()))
        keep = [True] * len(self.identities)
        for i, (j, score) in enumerate(neighbours):
            if i >= j or neighbours[j][0] != i or score < 0.995:
                continue
            a, b = i + self.known, j + self.known
            self.online[a] = F.normalize(
                self.weights[a] * self.online[a] + self.weights[b] * self.online[b], dim=0
            )
            self.weights[a] += self.weights[b]
            keep[b] = False
        self.online = self.online[keep]
        self.weights = self.weights[keep]
        self.identities = [v for v, use in zip(self.identities, keep) if use]
