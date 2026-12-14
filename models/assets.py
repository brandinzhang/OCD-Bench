"""Model files shared by the downloader, run fingerprints and runtime loader."""

from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("smile", "phe", "sync", "age", "ltc", "talon")
DINO = "pretrained/dino/dino_vitbase16_pretrain.pth"
MKEE = "upstream/ltc/mkee.py"
SHA256 = {
    DINO: "bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e",
    MKEE: "ddfb4bf4b2e27024de165b0c8f06100ee54e8a96de37f979ce1f47195d4d0191",
}
URL = {
    DINO: "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth",
    MKEE: "https://raw.githubusercontent.com/brandinzhang/LTC/44584bfddae5e6b82bbc182f68588a05e45365bb/mkee.py",
}


def assets_for(method):
    """Return relative paths and expected digests. SynC language vectors are separate."""
    if method not in (*METHODS, "all"):
        raise ValueError(f"Unknown method: {method}")
    return SHA256.copy() if method in ("ltc", "all") else {DINO: SHA256[DINO]}


@lru_cache(maxsize=8)
def _digest(path, inode, size, modified, changed):
    # A fresh validation model uses the same 343 MB backbone every five epochs.
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(path, sha256):
    path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run scripts/prepare_models.py with --download.")
    stat = path.stat()
    actual = _digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if actual != sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {sha256}, found {actual}")
    return path
