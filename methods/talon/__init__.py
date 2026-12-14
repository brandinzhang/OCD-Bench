"""Angular-margin training and causal model plus prototype adaptation."""

from math import cos, pi, sin
import torch
from torch import nn
from torch.nn import functional as F
from methods.base import OCDMethod, means, supcon


class Method(OCDMethod):
    def __init__(self, cfg, manifest):
        super().__init__(cfg, manifest)
        self.proto = nn.Parameter(torch.randn(self.known, self.encoder.width))

    def configure_optimizer(self):
        return torch.optim.AdamW(
            [
                dict(params=self.encoder.parameters(), lr=self.cfg["backbone_lr"]),
                dict(params=[self.proto], lr=self.cfg["prototype_lr"]),
            ],
            weight_decay=self.cfg["weight_decay"],
        )

    def encode(self, x):
        return F.normalize(self.encoder(x).float())

    @torch.no_grad()
    def initialize_training(self, loader):
        feats, labels = self.collect(loader, self.encode)
        self.proto.copy_(F.normalize(means(feats, labels, self.known)))

    def train_step(self, batch):
        (x1, x2), y = batch
        f1, f2 = self.encode(x1), self.encode(x2)
        m = self.cfg["angular_margin"]
        cosine = (f1 @ F.normalize(self.proto).T).float().clamp(-1, 1)
        phi = cosine * cos(m) - (1 - cosine.square()).clamp_min(1e-6).sqrt() * sin(m)
        phi = torch.where(cosine > cos(pi - m), phi, cosine - sin(pi - m) * m)
        logits = cosine.scatter(1, y[:, None], phi.gather(1, y[:, None]))
        ce = F.cross_entropy(logits * 30, y)
        con = supcon([f1, f2], y, 0.08)
        return ce + con, dict(ce=ce, supcon=con)

    def initialize(self, loader):
        feats, y = self.collect(loader, self.encode)
        self.online = F.normalize(means(feats, y, self.known))
        self.tta_params = [
            p
            for mod in self.encoder.last_block.modules()
            if isinstance(mod, nn.LayerNorm)
            for p in mod.parameters(recurse=False)
            if p.requires_grad
        ]
        self.adapt = torch.optim.SGD(self.tta_params, lr=0.01)
        self.images, self.labels, self.features = [], [], []

    def predict(self, sample):
        self.point = self.encode(sample).flatten()
        score, index = (self.online @ self.point).max(0)
        return int(index) if score >= self.cfg["similarity_threshold"] else len(self.online)

    def update(self, sample, prediction):
        if prediction == len(self.online):
            self.online = torch.cat((self.online, self.point.detach()[None]))
        self.labels.append(prediction)
        self.images.append(sample.detach())
        self.features.append(self.point.detach())
        if len(self.labels) == self.cfg["tta_batch_size"]:
            self.flush()

    def flush(self):
        if not self.labels:
            return
        # Only already issued predictions enter the TTA buffer.
        x = torch.cat(self.images)
        y = torch.tensor(self.labels, device=x.device)
        features = torch.stack(self.features)
        with torch.no_grad():
            for j in y.unique().tolist():
                members = features[y == j]
                n = len(members)
                if n <= 1:
                    continue
                old = j < self.known
                rate = self.cfg["old_prototype_update_rate" if old else "new_prototype_update_rate"]
                smooth = self.cfg["old_smoothing_constant" if old else "new_smoothing_constant"]
                alpha = rate * (members @ self.online[j]).mean().clamp(0, 1) * n / (n + smooth)
                self.online[j] = F.normalize(self.online[j].lerp(members.mean(0), alpha), dim=0)
        with torch.enable_grad():
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                features = self.encode(x)
            targets = F.normalize(self.online.detach())
            logp = F.log_softmax(30 * (features @ targets.T), 1)
            entropy = -(logp.exp() * logp).sum(1).mean()
            labels = y.unique()
            centers = F.normalize(torch.stack([features[y == i].mean(0) for i in labels]))
            alignment = (centers * targets[labels]).sum(1).mean()
            inter = 1 - (centers @ centers.T).clamp(-1, 1)
            distances = (
                inter[~torch.eye(len(labels), dtype=torch.bool, device=x.device)].mean()
                if len(labels) > 1
                else 0.0
            )
            loss = entropy - alignment - distances
            gradients = torch.autograd.grad(loss, self.tta_params)
            self.adapt.zero_grad(set_to_none=True)
            for p, g in zip(self.tta_params, gradients):
                p.grad = g
            torch.nn.utils.clip_grad_norm_(self.tta_params, 1.0)
            self.adapt.step()
        self.images, self.labels, self.features = [], [], []
