"""Support-only calibration and adaptive Gaussian expansion."""

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from torch.nn import functional as F

from methods.base import OCDMethod, supcon
from models.heads import OVAHead


class Method(OCDMethod):
    def __init__(self, cfg, manifest):
        super().__init__(cfg, manifest)
        self.head = OVAHead(self.encoder.width, self.known)

    def configure_optimizer(self):
        return torch.optim.SGD(
            [
                dict(params=self.encoder.parameters(), lr=self.cfg["lr"] * 5),
                dict(params=self.head.parameters(), lr=self.cfg["lr"]),
            ],
            lr=self.cfg["lr"],
            momentum=self.cfg["momentum"],
            weight_decay=self.cfg["weight_decay"],
        )

    def train_step(self, batch):
        views, y = batch
        proj, logits = self.head(self.encoder(torch.cat(views)))
        ce = F.cross_entropy(logits.float() / 0.1, y.repeat(2))
        contrast = supcon(F.normalize(proj.float()).chunk(2), y)
        return ce + 0.5 * contrast, dict(ce=ce, supcon=contrast)

    def descriptors(self, x):
        features = self.encoder(x)
        _, logits = self.head(features)
        return torch.cat((F.normalize(features.float()), logits.float().softmax(-1)), 1)

    def initialize(self, loader):
        # The loader contains only the calibration subset of the current support set.
        desc, y = self.collect(loader, self.descriptors)
        features, prob = desc.split((self.encoder.width, self.known), dim=1)
        conf = prob.max(1).values
        thresholds = []
        for i in range(self.known):
            scores = conf[y == i]
            thresholds.append(scores.mean() - (scores.std() if len(scores) > 1 else 0))
        thresholds = torch.stack(thresholds)
        beta = self.cfg["threshold_beta"]
        self.threshold = beta * thresholds + (1 - beta) * thresholds.mean()
        x = features.cpu().numpy()
        rank = np.linalg.matrix_rank(x - x.mean(0))
        self.effective_pca = min(int(rank), self.cfg["pca_dim"])
        if self.effective_pca < 1:
            raise ValueError("AGE requires nonconstant support calibration features")
        self.pca = PCA(self.effective_pca, svd_solver="full")
        x = self.pca.fit_transform(x).astype(float)
        y = y.cpu().numpy()
        self.eye = np.eye(self.effective_pca) * 1e-4
        self.global_cov = np.atleast_2d(np.cov(x, rowvar=False)) + self.eye
        self.centers = [x[y == i].mean(0) for i in range(self.known)]
        self.covs = [self.covariance(x[y == i], int((y == i).sum())) for i in range(self.known)]
        self.factors = [np.linalg.cholesky(c) for c in self.covs]
        self.counts = {}
        self.windows = {}

    def covariance(self, window, count):
        if len(window) < 2:
            return self.global_cov + self.eye
        cov = LedoitWolf().fit(window).covariance_
        prior = self.cfg["covariance_prior"] / (count + self.cfg["covariance_prior"])
        return (1 - prior) * cov + prior * self.global_cov + self.eye

    def predict(self, sample):
        desc = self.descriptors(sample)
        conf, label = desc[0, self.encoder.width :].max(0)
        self.point = None
        if conf > self.threshold[label]:
            return int(label)
        self.point = self.pca.transform(desc[:, : self.encoder.width].float().cpu().numpy())[
            0
        ].astype(float)
        factors = np.stack(self.factors)
        delta = self.point - np.stack(self.centers)
        # Each solve uses a triangular factor. Log-density preserves small likelihood ratios.
        from scipy.linalg import solve_triangular

        distances = np.array(
            [
                v @ v
                for v in (
                    solve_triangular(f, d, lower=True, check_finite=False)
                    for f, d in zip(factors, delta)
                )
            ]
        )
        logdet = 2 * np.log(np.diagonal(factors, axis1=1, axis2=2)).sum(1)
        best = int(np.argmin(logdet + distances))
        return len(self.centers) if best < self.known else best

    def update(self, sample, prediction):
        if self.point is None:
            return
        x = self.point
        if prediction == len(self.centers):
            prior = np.mean(self.covs, axis=0)
            self.centers.append(x.copy())
            self.covs.append(prior)
            self.factors.append(np.linalg.cholesky(prior))
            self.counts[prediction] = 1
            self.windows[prediction] = [x.copy()]
            return
        self.counts[prediction] += 1
        count = self.counts[prediction]
        self.centers[prediction] += (x - self.centers[prediction]) / count
        window = self.windows[prediction]
        window.append(x)
        if len(window) > self.cfg["window_size"]:
            window.pop(0)
        cov = self.covariance(np.stack(window), count)
        self.covs[prediction] = cov
        self.factors[prediction] = np.linalg.cholesky(cov)
