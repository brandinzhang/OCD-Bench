"""Official sources and local format checks for the external model files."""

import ast
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("smile", "phe", "sync", "age", "ltc", "talon")
DINO = "pretrained/dino/dino_vitbase16_pretrain.pth"
MKEE = "upstream/ltc/mkee.py"
URL = {
    DINO: "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth",
    MKEE: "https://raw.githubusercontent.com/brandinzhang/LTC/44584bfddae5e6b82bbc182f68588a05e45365bb/mkee.py",
}


def assets_for(method):
    """Map required relative paths to their download URLs."""
    if method not in (*METHODS, "all"):
        raise ValueError(f"Unknown method: {method}")
    return URL.copy() if method in ("ltc", "all") else {DINO: URL[DINO]}


@lru_cache(maxsize=8)
def _check_format(path, name, inode, size, modified, changed):
    # Repeated evaluations share the same backbone. Cache only a successful check.
    if name == DINO:
        import torch

        try:
            state = torch.load(path, map_location="meta", weights_only=True)
        except Exception as exc:
            raise ValueError(f"Cannot read DINO weights from {path}") from exc
        shapes = {
            "patch_embed.proj.weight": (768, 3, 16, 16),
            "pos_embed": (1, 197, 768),
            "blocks.11.attn.qkv.weight": (2304, 768),
        }
        if not isinstance(state, dict) or any(
            not isinstance(state.get(key), torch.Tensor) or state[key].shape != shape
            for key, shape in shapes.items()
        ):
            raise ValueError(f"Expected DINO v1 ViT-B/16 weights in {path}")
    elif name == MKEE:
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
        except SyntaxError as exc:
            raise ValueError(f"Invalid Python module: {path}") from exc
        if not any(
            isinstance(node, ast.ClassDef)
            and node.name == "MKEEGenerator"
            and any(isinstance(fn, ast.FunctionDef) and fn.name == "generate" for fn in node.body)
            for node in tree.body
        ):
            raise ValueError(f"Missing MKEEGenerator.generate in {path}")
    else:
        raise ValueError(f"Unknown model file: {name}")


def verify(path, name):
    path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run scripts/prepare_models.py with --download.")
    stat = path.stat()
    _check_format(path, name, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return path
