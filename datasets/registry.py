"""Load the published split metadata and expose only the requested image view."""

import hashlib
import json
import pickletools
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

DATASETS = (
    "imagenet100",
    "cifar10",
    "cifar100",
    "food101",
    "oxford_pets",
    "stanford_cars",
    "cub200",
)
SPLITS = Path(__file__).resolve().parent / "splits"
SEEDS = {"validation": (1028,), "final": (1027, 1028, 1029)}
CIFAR_BATCHES = {f"cifar-10-batches-py/data_batch_{i}": 10000 for i in range(1, 6)}
CIFAR_BATCHES["cifar-100-python/train"] = 50000


def digest(value):
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
    return hashlib.blake2b(encoded.encode(), digest_size=16).hexdigest()


def split_id(manifest):
    """Identify a fixed task by its protocol, dataset, stage and seed."""
    return "{protocol}/{dataset_name}/{stage}-{seed}".format_map(manifest)


def open_manifest(root, dataset, stage, seed):
    """Read the fixed split and check any external copy against the published task."""
    member = f"{stage}-{seed}.json"
    key = f"{dataset}/{member}"
    if dataset not in DATASETS or seed not in SEEDS.get(stage, ()):
        raise ValueError(f"Unknown split {key}")
    bundled = SPLITS / f"{dataset}.zip"
    with ZipFile(bundled) as source:
        doc = json.loads(source.read(member))

    archive = Path(root) / "splits" / bundled.name
    if archive.exists() and not archive.samefile(bundled):
        with ZipFile(archive) as source:
            supplied = json.loads(source.read(member))
        # Earlier releases may include extra provenance fields.
        if not isinstance(supplied, dict) or any(supplied.get(k) != v for k, v in doc.items()):
            raise ValueError(f"Split differs from the published manifest: {key}")

    support, query, stream = (doc[k + "_sample_ids"] for k in ("support", "query", "stream"))
    samples = doc["samples"]
    known, novel = doc["known_class_ids"], doc["novel_class_ids"]
    if (
        (doc["dataset_name"], doc["stage"], doc["seed"]) != (dataset, stage, seed)
        or doc["protocol"] != "fair-v1"
        or not known
        or not novel
        or len(set(known + novel)) != len(known) + len(novel)
        or len(support) + len(query) != len(samples)
        or set(support + query) != samples.keys()
        or len(stream) != len(query)
        or set(stream) != set(query)
        or {samples[i][1] for i in support} != set(range(len(known)))
        or {samples[i][1] for i in query} != set(range(len(known) + len(novel)))
    ):
        raise ValueError(f"Invalid split: {key}")
    return doc


def read_batch(base, name):
    """Read the sole raw image buffer without executing any pickle instructions."""
    rows = CIFAR_BATCHES.get(name)
    if rows is None:
        raise ValueError(f"Unknown CIFAR batch: {name}")
    pixels = None
    try:
        with (base / name).open("rb") as source:
            for op, value, _ in pickletools.genops(source):
                if op.name in ("BINSTRING", "BINBYTES") and len(value) == rows * 3072:
                    if pixels is not None:
                        raise ValueError("Multiple pixel buffers")
                    # pickletools decodes Python 2 BINSTRING as Latin-1.
                    pixels = value.encode("latin1") if isinstance(value, str) else value
    except (ValueError, EOFError, OverflowError) as exc:
        raise ValueError(f"Unexpected CIFAR training batch: {name}") from exc
    if pixels is None:
        raise ValueError(f"Unexpected CIFAR training batch: {name}")
    return np.frombuffer(pixels, dtype=np.uint8).reshape(rows, 3072)


class Samples:
    """Unlabelled views never expose a target to the online method."""

    def __init__(self, data_root, manifest, ids, transform, labelled):
        self.base = Path(data_root) / manifest["dataset_name"]
        self.ids = tuple(ids)
        samples = manifest["samples"]
        self.records = {i: samples[i] if labelled else (samples[i][0], None) for i in self.ids}
        self.transform = transform
        self.labelled = labelled
        self.cifar_arrays = {}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        locator, label = self.records[self.ids[index]]
        if "#" in locator:
            name, row = locator.rsplit("#", 1)
            if name not in self.cifar_arrays:
                self.cifar_arrays[name] = read_batch(self.base, name)
            pixels = self.cifar_arrays[name][int(row)].reshape(3, 32, 32).transpose(1, 2, 0)
            image = Image.fromarray(pixels)
        else:
            with Image.open(self.base / locator) as src:
                image = src.convert("RGB")
        value = self.transform(image)
        return (value, label) if self.labelled else value
