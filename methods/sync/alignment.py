"""Gaussian replay classifier from the ordinary SynC classifier-alignment entry points."""

import torch
from torch.nn import functional as F


def support_gaussians(features, labels, count):
    centers, factors = [], []
    identity = torch.eye(features.shape[1], dtype=torch.float64, device=features.device)
    for category in range(count):
        rows = features[labels == category].double()
        if not len(rows):
            raise ValueError(f"SynC support has no samples for known class {category}")
        center = rows.mean(0)
        residual = rows - center
        covariance = residual.T @ residual / max(len(rows) - 1, 1)
        centers.append(center.float())
        factors.append(torch.linalg.cholesky(covariance + 1e-5 * identity).float())
    return torch.stack(centers), torch.stack(factors)


@torch.enable_grad()
def align(prototypes, centers, support_factors, covariance_ids, epochs, cfg, rng):
    weights = torch.nn.Parameter(prototypes.detach().float().clone())
    learning_rate = cfg["alignment_lr"]
    optimizer = torch.optim.SGD(
        [weights], lr=learning_rate, momentum=cfg["momentum"], weight_decay=cfg["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=learning_rate * 1e-3
    )
    n, width = centers.shape
    samples = cfg["replay_per_class"]
    targets = torch.arange(n, device=centers.device).repeat_interleave(samples)
    for _ in range(epochs):
        with torch.no_grad():
            # Use the same Cholesky factors across epochs and across classes borrowing a covariance.
            batches = []
            for first in range(0, n, 16):
                stop = min(n, first + 16)
                noise = torch.randn(
                    stop - first, samples, width, device=centers.device, generator=rng
                )
                factors = support_factors[covariance_ids[first:stop]]
                batches.append(noise.bmm(factors.transpose(1, 2)) + centers[first:stop, None])
            features = torch.cat(batches).reshape(n * samples, width)
            order = torch.randperm(len(features), generator=rng, device=features.device)
        for indices in order.split(samples):
            scores = F.normalize(features[indices] @ weights.T, dim=1)
            loss = F.cross_entropy(scores, targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    return weights.detach()
