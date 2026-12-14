"""Verify the four published splits per dataset and prepare their native images."""

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.registry import CIFAR_BATCHES, DATASETS, SPLITS, Samples, open_manifest

# SHA-256 of the complete publisher archive. Only the referenced training files
# are installed. ImageNet-100 must be obtained separately under its own terms.
ARCHIVES = {
    "cifar10": (
        "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz",
        "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce",
    ),
    "cifar100": (
        "https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz",
        "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7",
    ),
    "cub200": (
        "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz",
        "0c685df5597a8b24909f6a7c9db6d11e008733779a671760afef78feb49bf081",
    ),
    "food101": (
        "https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz",
        "d97d15e438b7f4498f96086a4f7e2fa42a32f2712e87d3295441b2b6314053a4",
    ),
    "oxford_pets": (
        "https://thor.robots.ox.ac.uk/pets/images.tar.gz",
        "67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d",
    ),
    "stanford_cars": (
        "https://data.ciirc.cvut.cz/public/projects/2023FocalPosePP/StanfordCars/cars_train.tgz",
        "512b227b30e2f0a8aab9e09485786ab4479582073a144998da74d64b801fd288",
    ),
}


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch(url, expected, directory):
    archive = directory / url.rsplit("/", 1)[1]
    if not archive.exists():
        part = archive.with_name(archive.name + ".part")
        if part.is_symlink():
            raise ValueError(f"Refusing to download through a symlink: {part}")
        if not part.is_file() or sha256(part) != expected:
            command = [
                "curl",
                "-fL",
                "--connect-timeout",
                "15",
                "--continue-at",
                "-",
                "-o",
                str(part),
            ]
            if archive.name.startswith("cifar-"):
                # Resume the same pinned byte stream if the public server is slow.
                attempt = subprocess.run(
                    command + ["--speed-limit", "524288", "--speed-time", "15", url]
                )
                if attempt.returncode:
                    mirror = f"https://dataset.bj.bcebos.com/cifar/{archive.name}"
                    subprocess.run(command + ["--retry", "3", mirror], check=True)
            else:
                subprocess.run(command + ["--retry", "3", url], check=True)
        if sha256(part) != expected:
            raise ValueError(f"Unexpected archive checksum. Check the download at {part}")
        part.replace(archive)
    elif sha256(archive) != expected:
        raise ValueError(f"Existing archive has an unexpected checksum: {archive}")
    return archive


def install(archive, base, missing):
    """Only copy regular files on the manifest's allowlist, never tar paths or links."""
    base = base.resolve()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name).as_posix()
            if name not in missing:
                continue
            target = base / name
            if not member.isfile() or not target.resolve().is_relative_to(base):
                raise ValueError(f"Invalid archive member or destination: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as work:
                staged = Path(work) / "data"
                with tar.extractfile(member) as source, staged.open("wb") as out:
                    shutil.copyfileobj(source, out)
                # Atomic creation without overwriting existing data.
                os.link(staged, target)
            missing.remove(name)
            if not missing:
                return
    raise ValueError(f"{archive} is missing {len(missing)} required files")


def check_splits(root, dataset):
    val = open_manifest(root, dataset, "validation", 1028)
    common = None
    for seed in (1027, 1028, 1029):
        doc = open_manifest(root, dataset, "final", seed)
        support = set(doc["support_sample_ids"])
        if support.intersection(doc["stream_sample_ids"]):
            raise ValueError("Support/query overlap")
        common = support if common is None else common & support
    if set(val["samples"]) != common:
        raise ValueError("Validation pool differs from the shared support intersection")
    if dataset == "imagenet100":
        wnids = sorted({key.split("/")[1] for key in doc["samples"]})
        if wnids != (SPLITS / "imagenet100-wnids.txt").read_text().splitlines():
            raise ValueError("ImageNet class order mismatch")
    return doc


def prepare(root, dataset, download=False, splits_only=False):
    doc = check_splits(root, dataset)
    print(
        f"{dataset}: four verified splits, {len(doc['samples']):,} training-pool samples",
        flush=True,
    )
    if splits_only:
        return
    base = root / dataset
    files = {locator.partition("#")[0] for locator, _ in doc["samples"].values()}
    missing = {name for name in files if not (base / name).is_file()}
    if missing:
        if not download or dataset not in ARCHIVES:
            raise FileNotFoundError(
                f"{dataset}: {len(missing):,} missing files, e.g. {base / min(missing)}. "
                "See docs/DATA.md for the expected directory layout."
            )
        base.mkdir(parents=True, exist_ok=True)
        install(fetch(*ARCHIVES[dataset], base), base, missing)
    for name in files:
        path = base / name
        if not path.stat().st_size:
            raise ValueError(f"Empty file: {path}")
        if name in CIFAR_BATCHES and sha256(path) != CIFAR_BATCHES[name]:
            raise ValueError(f"Unexpected CIFAR batch checksum: {path}")
    # Only read images from the support set for this smoke check.
    probe = Samples(root, doc, doc["support_sample_ids"][:1], lambda image: image.size, False)
    print(f"{dataset}: {len(files):,} files present, support image {probe[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--download", action="store_true", help="Fetch missing public archives using curl"
    )
    mode.add_argument(
        "--splits-only", action="store_true", help="Verify manifests without reading images"
    )
    args = parser.parse_args()
    selected = DATASETS if args.dataset == "all" else (args.dataset,)
    failed = []
    for dataset in selected:
        try:
            prepare(args.data_root, dataset, args.download, args.splits_only)
        except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
            print(f"{dataset}: {error}", file=sys.stderr)
            failed.append(dataset)
    if failed:
        raise SystemExit("Not ready: " + ", ".join(failed))


if __name__ == "__main__":
    main()
