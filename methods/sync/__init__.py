import copy
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from methods.base import OCDMethod, means, supcon
from .alignment import support_gaussians, align


def language_features(dataset, stage, ids):
    """Load only the support class rows, in the original semantic order."""
    folder = Path(__file__).parent / "priors"
    path = folder / f"{dataset}-{stage}.npz"
    info = json.loads((folder / "sources.json").read_text())[path.name]
    if info["rows"] != len(ids):
        raise ValueError(f"Unexpected number of known classes for {path.name}")
    with np.load(path, allow_pickle=False) as data:
        vectors = data["embeddings"]
        if data["class_ids"].tolist() != list(ids) or vectors.shape != (len(ids), 384):
            raise ValueError("Language features do not match known classes")
        if not np.isfinite(vectors).all():
            raise ValueError(f"Invalid language vectors in {path.name}")
        return torch.from_numpy(vectors).float()


class Method(OCDMethod):
    def __init__(self, cfg, manifest):
        super().__init__(cfg, manifest)
        text = language_features(
            manifest["dataset_name"], cfg["stage"], manifest["known_class_ids"]
        )
        self.register_buffer("text", text)
        self.register_buffer("centroid", torch.zeros_like(self.text))
        # The SBERT branch in nearest_mean_fine.py requests the 384-D projection.
        self.head = nn.Sequential(
            nn.Linear(self.encoder.width, 2048),
            nn.GELU(),
            nn.Linear(2048, 2048),
            nn.GELU(),
            nn.Linear(2048, text.shape[1]),
        )
        for layer in self.head.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)
        self.step_limit = None
        self.head.requires_grad_(False)  # official optimizer only receives model.parameters()

    def encode(self, x):
        return F.normalize(self.head(self.encoder(x)).float())

    def train_step(self, batch):
        views, y = batch
        features = list(self.encode(torch.cat(views)).chunk(2)) + [self.text[y]]
        if self.epoch > 11:
            features.append(self.centroid[y])
        loss = supcon(features, y)
        return loss, dict(supcon=loss)

    @torch.no_grad()
    def finish_epoch(self, loader):
        def augmented():
            for views, y in loader:
                yield views[0], y

        feats, y = self.collect(augmented(), self.encode)
        self.centroid.copy_(means(feats, y, self.known))

    def initialize(self, loader):
        from engine.data import make_transforms
        from torch.utils.data import DataLoader

        # The alignment entry points compute known statistics using the first augmented support view.
        data = copy.copy(loader.dataset)
        data.transform = make_transforms(self.cfg)[0].transform
        support = DataLoader(
            data,
            batch_size=loader.batch_size,
            num_workers=loader.num_workers,
            shuffle=False,
            pin_memory=loader.pin_memory,
        )
        self.rng = torch.Generator(device=self.device).manual_seed(self.cfg["seed"])
        self.cov_rng = random.Random(self.cfg["seed"])
        initial, labels = self.collect(support, self.encode)
        prototypes = means(initial, labels, self.known)
        feats, labels = self.collect(support, self.encode)
        self.centers, self.factors = support_gaussians(feats, labels, self.known)
        self.covariance_ids = list(range(self.known))
        self.online = align(
            prototypes,
            self.centers,
            self.factors,
            self.covariance_ids,
            self.cfg["alignment_epochs"],
            self.cfg,
            self.rng,
        )
        feats, labels = self.collect(support, self.encode)
        scores = (feats * self.online[labels]).sum(1)
        values = [scores[labels == i] for i in range(self.known)]
        mu = torch.stack([v.mean() for v in values])
        std = torch.stack([v.std() if len(v) > 1 else v.new_zeros(()) for v in values])
        self.threshold = mu - self.cfg["k"] * std
        dataset = self.cfg["dataset"]
        group = (
            "imagenet"
            if dataset == "imagenet100"
            else "cifar" if dataset.startswith("cifar") else "fine"
        )
        self.update_every, self.update_epochs = self.cfg["online_alignment"][group]
        self.realignments = 0
        self.online_steps = 0
        self.skipped_refits = 0

    def predict(self, sample):
        self.point = self.encode(sample).float()
        margin, index = ((self.point @ self.online.T).flatten() - self.threshold).max(0)
        self.nearest = int(index)
        return self.nearest if margin >= 0 else len(self.online)

    def update(self, sample, prediction):
        if prediction != len(self.online):
            return
        self.online = torch.cat((self.online, self.point))
        self.threshold = torch.cat((self.threshold, self.threshold[self.nearest].reshape(1)))
        # The released CA functions sample a known covariance uniformly.
        self.covariance_ids.append(self.cov_rng.randrange(self.known))
        self.centers = torch.cat((self.centers, self.point))
        if (len(self.online) - self.known) % self.update_every == 0:
            # An epoch takes one SGD minibatch per current class. Never split a fit.
            cost = self.update_epochs * len(self.online)
            if self.step_limit is not None and self.online_steps + cost > self.step_limit:
                self.skipped_refits += 1
                return
            self.online_steps += cost
            self.online = align(
                self.online,
                self.centers,
                self.factors,
                self.covariance_ids,
                self.update_epochs,
                self.cfg,
                self.rng,
            )
            self.realignments += 1
