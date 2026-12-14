"""Resolve a DINO run, separate offline from online settings, and pin its inputs."""

import csv
from functools import lru_cache
import hashlib
from importlib.metadata import version
from pathlib import Path

import yaml

from datasets.registry import DATASETS, digest
from models.assets import METHODS, DINO, assets_for, verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1027, 1028, 1029)
COARSE = {"cifar10", "cifar100", "imagenet100"}


@lru_cache
def grid(method):
    if method not in METHODS:
        raise ValueError(method)
    return yaml.safe_load((ROOT / "configs" / f"{method}.yaml").read_text())


def groups(method):
    """One training trajectory per distinct set of offline parameters."""
    spec = grid(method)
    shared = {}
    for name, values in spec["candidates"].items():
        key = digest({k: v for k, v in values.items() if k not in spec["online_only"]})
        shared.setdefault(key, []).append(name)
    return list(shared.values())


@lru_cache
def implementation(method):
    sources = {}
    for folder in (
        "datasets",
        "engine",
        "evaluation",
        "models",
        "models/backbones",
        "methods",
        f"methods/{method}",
    ):
        for p in (ROOT / folder).glob("*.py"):
            sources[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digest(sources)


@lru_cache
def assets(method):
    files = assets_for(method)
    for name, expected in files.items():
        verify(ROOT / name, expected)
    return files


def configuration(method, dataset, name, seed, stage, workers):
    if dataset not in DATASETS or seed not in SEEDS or stage not in ("validation", "final"):
        raise ValueError("Invalid dataset, seed or stage")
    spec = grid(method)
    cfg = {**spec["training"], **spec["candidates"][name]}
    if dataset in COARSE and "coarse_epochs" in spec:
        cfg["max_epochs"] = spec["coarse_epochs"]
    if method == "ltc":
        cfg["initial_tau"] = round(spec["initial_tau"][dataset] + cfg.pop("tau_offset"), 2)
    if method == "sync":
        prior = ROOT / "methods/sync/priors" / f"{dataset}-{stage}.npz"
        cfg["text_sha256"] = hashlib.sha256(prior.read_bytes()).hexdigest()
    return dict(
        cfg,
        method=method,
        dataset=dataset,
        config_id=name,
        seed=seed,
        stage=stage,
        workers=workers,
        backbone="dino_vitb16",
        weight=DINO,
        resolution=224,
        assets=assets(method),
        implementation_sha256=implementation(method),
        libraries={
            p: version(p)
            for p in ("torch", "torchvision", "timm", "numpy", "scipy", "scikit-learn")
        },
    )


def training_key(cfg, manifest):
    skip = {"config_id", *grid(cfg["method"])["online_only"]}
    offline = {k: v for k, v in cfg.items() if k not in skip}
    return digest({"split": manifest["manifest_sha256"], "training": offline})


def published_selection(method, dataset):
    """Select from validation measurements only. The final scores are never loaded."""
    with (ROOT / "results/search.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r["method"], r["dataset"]) == (method, dataset)]
    best = choose(method, rows)
    if [r["config_id"] for r in rows if r["selected"] == "1"] != [best["config_id"]]:
        raise ValueError("Published selection does not match the validation winner")
    return best


def choose(method, rows):
    if len(rows) != 5 or {r["config_id"] for r in rows} != set(grid(method)["candidates"]):
        raise ValueError(f"Expected all five validation candidates for {method}")
    if len({r["manifest_sha256"] for r in rows}) != 1:
        raise ValueError("Cannot compare candidates on different splits")
    row = min(rows, key=lambda r: (-float(r["val_aauc_h"]), int(r["best_epoch"]), r["config_id"]))
    return dict(
        config_id=row["config_id"],
        best_epoch=int(row["best_epoch"]),
        validation_sha256=row["manifest_sha256"],
    )
