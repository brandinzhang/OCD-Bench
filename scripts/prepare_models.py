"""Check model files offline or download the missing files for a method."""

import argparse
from http.client import HTTPException
import os
from pathlib import Path
import re
import shutil
import sys
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.assets import DINO, METHODS, ROOT, assets_for, verify

from datasets.registry import DATASETS


def download(path, name, url):
    """Resume a partial HTTPS transfer. A verified file is published atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    # Resume the large checkpoint. Always fetch Python source in a single response.
    offset = partial.stat().st_size if name == DINO and partial.is_file() else 0
    if offset:
        # A previous process may have stopped between its final read and rename.
        try:
            verify(partial, name)
        except ValueError:
            pass
        else:
            os.replace(partial, path)
            return
    request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    with urlopen(request, timeout=90) as reply:
        if reply.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", reply.headers.get("Content-Range", ""))
            if not match or int(match[1]) != offset or int(match[2]) + 1 != int(match[3]):
                raise OSError(f"Unexpected range returned by {url}")
            expected_size = int(match[3])
        elif reply.status == 200:
            expected_size = int(reply.headers.get("Content-Length", 0))
        else:
            raise OSError(f"HTTP {reply.status} for {url}")
        with partial.open("ab" if reply.status == 206 and offset else "wb") as target:
            shutil.copyfileobj(reply, target, length=1024 * 1024)
        if expected_size and partial.stat().st_size != expected_size:
            raise OSError(f"Incomplete transfer from {url}")
    verify(partial, name)
    os.replace(partial, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument(
        "--dataset",
        choices=(*DATASETS, "all"),
        default="all",
        help="Visual weights are shared across datasets.",
    )
    parser.add_argument("--download", action="store_true", help="Fetch missing files only.")
    args = parser.parse_args()
    failed = False
    for name, url in assets_for(args.method).items():
        path = ROOT / name
        try:
            if args.download and not path.exists():
                print(f"Downloading {name}", flush=True)
                download(path, name, url)
            verify(path, name)
            print(f"OK  {name}")
        except (OSError, HTTPException, ValueError) as exc:
            print(exc, file=sys.stderr)
            failed = True
    if args.method in ("all", "sync"):
        from methods.sync import language_features
        from datasets.registry import open_manifest

        for dataset in DATASETS if args.dataset == "all" else (args.dataset,):
            for stage in ("validation", "final"):
                split = open_manifest(ROOT / "datasets", dataset, stage, 1028)
                language_features(dataset, stage, split["known_class_ids"])
            print(f"OK  {dataset} SynC text features")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
