"""Render the published DINO tables, or score only the complete cohorts of a local run."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
DATA = ("imagenet100", "cifar10", "cifar100", "food101", "oxford_pets", "stanford_cars", "cub200")
COLUMNS = ("ImageNet-100", "CIFAR-10", "CIFAR-100", "Food-101", "Pets", "Cars", "CUB")
NAMES = {
    "smile": "SMILE",
    "phe": "PHE",
    "sync": "SynC†",
    "age": "AGE",
    "ltc": "LTC",
    "talon": "TALON",
}
SEEDS = (1027, 1028, 1029)


def csv_rows(name):
    with (ROOT / "results" / name).open(newline="") as f:
        return list(csv.DictReader(f))


def local_rows(root):
    """Never fill missing local results with the published numbers."""
    import yaml
    from datasets.registry import open_manifest
    from evaluation.evaluator import replay

    for path in sorted((root / "final").glob("*/*/*/seed_*/completed.json")):
        folder = path.parent
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        run = json.loads(path.read_text())
        online = json.loads((folder / "online.json").read_text())
        ds, method, seed = cfg["dataset"], cfg["method"], cfg["seed"]
        manifest = open_manifest(ROOT / "datasets", ds, "final", seed)
        if (
            run["manifest_sha256"] != manifest["manifest_sha256"]
            or run["training_key"] != online["training_key"]
            or run["manifest_sha256"] != online["manifest_sha256"]
            or run["best_epoch"] != online["epoch"]
            or cfg["selection"]["config_id"] != cfg["config_id"]
            or cfg["selection"]["best_epoch"] != run["best_epoch"]
            or online["step_limit"] != len(manifest["stream_sample_ids"])
        ):
            raise ValueError(f"Run metadata mismatch at {folder}")
        scores, _ = replay(manifest, folder / "predictions.jsonl")
        yield dict(
            method=method,
            dataset=ds,
            seed=seed,
            config_id=cfg["config_id"],
            **online,
            **scores,
        )


def index(rows, complete=True):
    values, splits, choices = {}, {}, {}
    for r in rows:
        method, ds, seed = r["method"], r["dataset"], int(r["seed"])
        key = (method, ds, seed)
        if method not in NAMES or ds not in DATA or seed not in SEEDS or key in values:
            raise ValueError(f"Invalid or duplicate entry {key}")
        split = r["manifest_sha256"]
        choice = (r["config_id"], int(r["epoch"]))
        if (
            splits.setdefault((ds, seed), split) != split
            or choices.setdefault((method, ds), choice) != choice
        ):
            raise ValueError(f"Different split or selection for {key}")
        if not 0 <= int(r["online_steps"]) <= int(r["step_limit"]):
            raise ValueError(f"Online budget exceeded for {key}")
        scores = {k: float(r[k]) * 100 for k in ("aauc_h", "aauc_avg")}
        if not all(isfinite(x) and 0 <= x <= 100 for x in scores.values()):
            raise ValueError(f"Invalid score for {key}")
        values[key] = scores
    if complete and len(values) != len(NAMES) * len(DATA) * len(SEEDS):
        raise ValueError("Incomplete release results")
    return values


def scores(values, metric, zh=False):
    label = "方法" if zh else "Method"
    macro = "宏平均" if zh else "Macro"
    lines = ["| " + " | ".join([label, *COLUMNS, macro]) + " |", "|:---|" + ":---:|" * 8]

    def fmt(a, *, highlight=False):
        if not a:
            return "N/A"
        value = f"{mean(a):.2f}"
        if highlight:
            value = f"**{value}**"
        return f"{value}<br><sub>± {stdev(a):.2f}</sub>"

    ranked = []
    for m in NAMES:
        sets = [[values[m, d, s][metric] for s in SEEDS if (m, d, s) in values] for d in DATA]
        sets = [v if len(v) == 3 else [] for v in sets]
        macro_values = [mean(xs) for xs in zip(*sets)]
        cells = [
            NAMES[m],
            *map(fmt, sets),
            fmt(macro_values, highlight=True),
        ]
        ranked.append(
            (
                m == "sync",
                -mean(macro_values) if macro_values else 1,
                m,
                "| " + " | ".join(cells) + " |",
            )
        )
    return "\n".join([*lines, *(r[-1] for r in sorted(ranked))])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results-dir", type=Path, help="Read completed local runs instead of the release CSV"
    )
    p.add_argument("--lang", choices=["zh", "en"], default="zh")
    a = p.parse_args()
    zh = a.lang == "zh"
    if a.results_dir is not None and not (a.results_dir / "final").is_dir():
        p.error("No local final runs found")
    values = index(
        local_rows(a.results_dir) if a.results_dir else csv_rows("runs.csv"), not a.results_dir
    )
    for metric, title in [("aauc_h", "AAUC-H"), ("aauc_avg", "AAUC-Avg")]:
        print(f"## {title} ↑ (%)\n\n" + scores(values, metric, zh) + "\n")
