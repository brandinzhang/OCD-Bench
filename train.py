"""Reproduce locked DINO runs or conduct the five-candidate validation search."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from datasets.registry import DATASETS, open_manifest
from engine.config import (
    METHODS,
    ROOT,
    SEEDS,
    choose,
    grid,
    groups,
    implementation,
    published_selection,
)


def local_selection(root, method, dataset):
    rows = []
    for name in grid(method)["candidates"]:
        source = root / "validation" / dataset / method / name / "seed_1028" / "completed.json"
        if not source.exists():
            raise FileNotFoundError(f"Missing {source}. Run --stage search first.")
        row = json.loads(source.read_text())
        if row["implementation_sha256"] != implementation(method) or row["config_id"] != name:
            raise ValueError("Local validation uses different code or candidate")
        rows.append(dict(row, val_aauc_h=row["best_score"]))
    return choose(method, rows)


def prepare(args):
    for script, flag, value in [
        ("prepare_models", "--method", args.method),
        ("prepare_data", "--dataset", args.dataset),
    ]:
        cmd = [sys.executable, str(ROOT / "scripts" / f"{script}.py"), flag, value]
        if script == "prepare_models":
            cmd.extend(["--dataset", args.dataset])
        if not args.offline:
            cmd.append("--download")
        subprocess.run(cmd, check=True)


def launch(args, method, dataset):
    validation = args.stage == "search"
    if validation:
        jobs = [(ids, 1028) for ids in groups(method)]
        selection = None
    else:
        selection = (
            local_selection(args.output, method, dataset)
            if args.selection == "local"
            else published_selection(method, dataset)
        )
        split = open_manifest(ROOT / "datasets", dataset, "validation", 1028)
        if selection["validation_sha256"] != split["manifest_sha256"]:
            raise ValueError("Validation manifest differs from the locked selection")
        seeds = SEEDS if args.seed == "all" else [int(args.seed)]
        jobs = [([selection["config_id"]], s) for s in seeds]
    stage = "validation" if validation else "final"
    for ids, seed in jobs:
        print(
            stage,
            dataset,
            ",".join(ids),
            f"seed={seed}",
            "early stopping" if validation else f"epochs={selection['best_epoch']}",
            flush=True,
        )
        if args.dry_run:
            continue
        from engine.trainer import run

        lock = args.output / ".locks" / f"{stage}-{dataset}-{method}-{seed}.lock"
        lock.parent.mkdir(exist_ok=True, parents=True)
        with lock.open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(method, dataset, ids, seed, stage, args.output, selection, args.workers)
    if validation and not args.dry_run:
        print("Validation selection:", local_selection(args.output, method, dataset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*METHODS, "all"), default="smile")
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="cifar10")
    parser.add_argument("--seed", default="1028", choices=(*map(str, SEEDS), "all"))
    parser.add_argument("--stage", choices=("search", "final"), default="final")
    parser.add_argument("--selection", choices=("published", "local"), default="published")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--dry-run", action="store_true", help="Check the plan without downloads or a GPU"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Require local datasets and model files"
    )
    args = parser.parse_args()
    if args.workers < 0 or (
        args.stage == "search" and (args.seed != "1028" or args.selection != "published")
    ):
        parser.error("Use nonnegative workers. Search requires seed 1028 and no selection option.")
    if not args.dry_run:
        import torch

        if not torch.cuda.is_available():
            parser.error("CUDA is required for training. Use --dry-run to check the plan on CPU.")
        prepare(args)
    for dataset in DATASETS if args.dataset == "all" else [args.dataset]:
        for method in METHODS if args.method == "all" else [args.method]:
            launch(args, method, dataset)


if __name__ == "__main__":
    main()
