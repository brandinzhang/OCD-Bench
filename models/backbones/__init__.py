"""DINO v1 ViT-B/16. Only transformer block 11 is fine-tuned."""

from functools import lru_cache
import importlib.util
import sys

import torch
from torch import nn

from models.assets import DINO, MKEE, ROOT, SHA256, verify


@lru_cache(maxsize=1)
def official(method, filename):
    """Load the single external component used by the visual LTC adapter."""
    if (method, filename) != ("ltc", "mkee.py"):
        raise ValueError(f"No external module for {method}/{filename}")
    path = verify(MKEE, SHA256[MKEE])
    spec = importlib.util.spec_from_file_location("_ocd_ltc_mkee", path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


class VisualEncoder(nn.Module):
    kind = "dino_vitb16"
    width = 768

    def __init__(self, cfg):
        super().__init__()
        if cfg["backbone"] != self.kind or cfg.get("resolution", 224) != 224:
            raise ValueError("This track requires DINO v1 ViT-B/16 at 224 × 224")
        path = verify(cfg["weight"], SHA256[DINO])
        import timm

        self.network = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.network.load_state_dict(weights, strict=True)
        self.network.requires_grad_(False)
        self.last_block.requires_grad_(True)

    @property
    def last_block(self):
        return self.network.blocks[-1]

    def forward(self, images):
        return self.network(images)
