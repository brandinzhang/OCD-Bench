import csv
import json
from pathlib import Path

import numpy as np

from datasets.registry import split_id
from .clustering import novel_b3
from .hungarian import comparisons
from .online import prefix_scores
from .semantic import old_f1


def score(truth, predictions, k, interval=1):
    y, p = np.asarray(truth, dtype=np.int64), np.asarray(predictions, dtype=np.int64)
    if y.ndim != 1 or p.shape != y.shape or (p < 0).any() or (y < 0).any() or k < 1 or not len(y):
        raise ValueError("expected nonempty parallel vectors of nonnegative semantic IDs")
    metrics, curve = prefix_scores(y, p, k, interval)
    old = y < k
    metrics.update(
        comparisons(y, p, k),
        **novel_b3(y, p, k),
        f_old=old_f1(y, p, k),
        k2n=float((p[old] >= k).mean()) if old.any() else 0.0,
        n2k=float((p[~old] < k).mean()) if (~old).any() else 0.0,
    )
    return metrics, curve


def replay(manifest, dump, interval=1):
    task = split_id(manifest)
    predictions = []
    stream = manifest["stream_sample_ids"]
    with Path(dump).open() as f:
        for index, line in enumerate(f):
            row = json.loads(line)
            if (
                index >= len(stream)
                or row["sample_id"] != stream[index]
                or row["step"] != index + 1
                or row.get("split_id", task) != task
                or type(row["prediction"]) is not int
            ):
                raise ValueError(f"prediction does not match manifest at step {index+1}")
            predictions.append(row["prediction"])
    if len(predictions) != len(stream):
        raise ValueError("truncated stream")
    return score(
        [manifest["samples"][i][1] for i in stream],
        predictions,
        len(manifest["known_class_ids"]),
        interval,
    )


def write_scores(folder, metrics, curve):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "online_curve.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ("step", "old_union_accuracy", "novel_union_accuracy", "aauc_old", "aauc_new", "aauc_h")
        )
        w.writerows(curve)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
