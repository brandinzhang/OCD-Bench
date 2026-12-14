"""Shared losses, compact offline checkpoints and support extraction."""

import os
from pathlib import Path

import torch
from torch import nn

from models.backbones import VisualEncoder


def supcon(views, labels, temperature=0.07):
    features = torch.cat(views).float()
    labels = labels.repeat(len(views))
    diagonal = torch.eye(len(features), dtype=torch.bool, device=features.device)
    positive = labels[:, None].eq(labels) & ~diagonal
    logits = (features @ features.T) / temperature
    normalizer = torch.logsumexp(logits.masked_fill(diagonal, -torch.inf), dim=1, keepdim=True)
    log_prob = (logits - normalizer).masked_fill(~positive, 0.0)
    return -(temperature / 0.07) * (log_prob.sum(1) / positive.sum(1)).mean()


def means(features, labels, k):
    return torch.stack([features[labels == i].mean(0) for i in range(k)])


def atomic_save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(data, temp)
    os.replace(temp, path)


class OCDMethod(nn.Module):
    """Each stream starts on a fresh offline model, then calls initialize once."""

    def __init__(self, cfg, manifest):
        super().__init__()
        self.cfg = cfg
        self.known = len(manifest["known_class_ids"])
        self.encoder = VisualEncoder(cfg)
        self.epoch = 0
        self.online = None

    @property
    def device(self):
        return next(self.parameters()).device

    def configure_optimizer(self):
        params = [p for p in self.parameters() if p.requires_grad]
        kwargs = dict(lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])
        if self.cfg["optimizer"] == "sgd":
            return torch.optim.SGD(params, momentum=self.cfg["momentum"], **kwargs)
        if self.cfg["optimizer"] == "adamw":
            return torch.optim.AdamW(params, **kwargs)
        raise ValueError(f"Unsupported optimizer: {self.cfg['optimizer']}")

    def reset_online_state(self):
        self.online = None

    def offline_tensors(self):
        # Restore immutable encoder parameters from the verified DINO checkpoint.
        frozen = {f"encoder.{n}" for n, p in self.encoder.named_parameters() if not p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k not in frozen}

    def save_checkpoint(self, path):
        atomic_save(self.offline_tensors(), path)

    def load_tensors(self, tensors):
        if tensors.keys() != self.offline_tensors().keys():
            raise ValueError("Checkpoint keys differ from architecture")
        self.load_state_dict(tensors, strict=False)

    def load_checkpoint(self, path):
        self.load_tensors(torch.load(path, map_location="cpu", weights_only=True))
        self.reset_online_state()

    @torch.no_grad()
    def collect(self, loader, fn):
        values, targets = [], []
        self.eval()
        for images, labels in loader:
            with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                features = fn(images.to(self.device))
            values.append(features.float())
            targets.append(labels.to(self.device))
        return torch.cat(values), torch.cat(targets)
