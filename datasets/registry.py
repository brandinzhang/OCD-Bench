"""Load the published split metadata and expose only the requested image view."""

import hashlib
import json
import pickle
from pathlib import Path
from zipfile import ZipFile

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
PINS = json.loads((SPLITS / "sha256.json").read_text())
# Official Python training batches. Never deserialize an unverified pickle.
CIFAR_BATCHES = {
    "cifar-10-batches-py/data_batch_1": "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd",
    "cifar-10-batches-py/data_batch_2": "766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8",
    "cifar-10-batches-py/data_batch_3": "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9",
    "cifar-10-batches-py/data_batch_4": "3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b",
    "cifar-10-batches-py/data_batch_5": "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154",
    "cifar-100-python/train": "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b",
}


def digest(value):
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


def open_manifest(root, dataset, stage, seed):
    """Load one immutable experiment without extracting any files."""
    member = f"{stage}-{seed}.json"
    key = f"{dataset}/{member}"
    if dataset not in DATASETS or key not in PINS:
        raise ValueError(f"Unknown split {key}")
    archive = Path(root) / "splits" / f"{dataset}.zip"
    if not archive.exists():
        # An external data root only needs to contain the image directories.
        archive = SPLITS / f"{dataset}.zip"
    with ZipFile(archive) as source:
        raw = source.read(member)
    if hashlib.sha256(raw).hexdigest() != PINS[key]:
        raise ValueError(f"Split file differs from the published manifest: {key}")
    doc = json.loads(raw)
    expected = doc.pop("manifest_sha256")
    if digest(doc) != expected:
        raise ValueError(f"Manifest integrity check failed: {key}")
    doc["manifest_sha256"] = expected
    return doc


def read_batch(base, name):
    data = (base / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != CIFAR_BATCHES[name]:
        raise ValueError(f"Unexpected CIFAR training batch: {name}")
    return pickle.loads(data, encoding="latin1")["data"]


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
