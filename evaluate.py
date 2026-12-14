"""Score a full committed stream at a chosen prefix interval, without loading the model."""

import argparse
import json
from pathlib import Path
import yaml
from datasets.registry import open_manifest
from evaluation.evaluator import replay, write_scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory containing config.yaml and predictions.jsonl",
    )
    p.add_argument("--interval", "--aauc-interval", type=int, default=1)
    p.add_argument(
        "--output-dir", type=Path, help="Write metrics and a curve here. Default: print only."
    )
    args = p.parse_args()
    cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    if args.output_dir and args.output_dir.resolve() == args.run_dir.resolve():
        p.error("Choose an output directory separate from the original run")
    manifest = open_manifest(
        Path(__file__).resolve().parent / "datasets", cfg["dataset"], cfg["stage"], cfg["seed"]
    )
    scores, curve = replay(manifest, args.run_dir / "predictions.jsonl", args.interval)
    if args.output_dir:
        write_scores(args.output_dir, scores, curve)
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
