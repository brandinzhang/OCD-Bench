"""CPU-only checks without downloads, private data or full ViT weights."""

from importlib import import_module
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import yaml

from methods.base import OCDMethod
from methods.phe import separation
from models.assets import DINO, MKEE, ROOT, assets_for, verify
from models.backbones import VisualEncoder
from scripts.prepare_models import download


class TinyEncoder(nn.Module):
    width = 16

    def __init__(self, cfg):
        super().__init__()
        self.frozen = nn.Linear(12, self.width).requires_grad_(False)
        self.last_block = nn.LayerNorm(self.width)

    def forward(self, x):
        return self.last_block(self.frozen(x.flatten(1)))


class TestFiles(unittest.TestCase):
    def test_required_files(self):
        for name in ("age", "phe", "smile", "sync", "talon"):
            self.assertEqual(set(assets_for(name)), {DINO})
        self.assertEqual(set(assets_for("ltc")), {DINO, MKEE})
        with self.assertRaises(ValueError):
            assets_for("invalid")

    def test_resume_and_model_format(self):
        # Expanded scalar views reproduce the expected shapes without a full checkpoint.
        checkpoint = BytesIO()
        torch.save({
            "patch_embed.proj.weight": torch.ones(1).expand(768, 3, 16, 16),
            "pos_embed": torch.ones(1).expand(1, 197, 768),
            "blocks.11.attn.qkv.weight": torch.ones(1).expand(2304, 768),
        }, checkpoint)
        data = checkpoint.getvalue()
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "model.pth"
            target.with_suffix(".pth.part").write_bytes(data[:32])
            response = BytesIO(data[32:])
            response.status = 206
            response.headers = {"Content-Range": f"bytes 32-{len(data)-1}/{len(data)}"}
            with patch("scripts.prepare_models.urlopen", return_value=response) as get:
                download(target, DINO, "https://example.org/file")
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=32-")
            self.assertEqual(target.read_bytes(), data)
            torch.save({"wrong": torch.zeros(1)}, target)
            with self.assertRaises(ValueError):
                verify(target, DINO)

    def test_incomplete_download_keeps_partial(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "model.pth"
            response = BytesIO(b"abc")
            response.status = 200
            response.headers = {"Content-Length": "6"}
            with patch("scripts.prepare_models.urlopen", return_value=response):
                with self.assertRaisesRegex(OSError, "Incomplete transfer"):
                    download(target, DINO, "https://example.org/file")
            self.assertFalse(target.exists())
            self.assertEqual(target.with_suffix(".pth.part").read_bytes(), b"abc")

    def test_generator_check_does_not_run_source(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "mkee.py"
            target.write_text("raise RuntimeError()\nclass MKEEGenerator:\n    def generate(self): pass\n")
            self.assertEqual(verify(target, MKEE), target)
            target.write_text("class MKEEGenerator: pass")
            with self.assertRaises(ValueError):
                verify(target, MKEE)

    def test_fine_tune_last_block_only(self):
        net = nn.Module()
        net.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(12)])
        net.norm = nn.LayerNorm(4)
        timm = SimpleNamespace(create_model=lambda *a, **kw: net)
        with (
            patch.dict(sys.modules, {"timm": timm}),
            patch("models.backbones.verify"),
            patch("torch.load", return_value=net.state_dict()),
        ):
            model = VisualEncoder({"weight": DINO, "backbone": "dino_vitb16"})
        trainable = {n for n, p in model.network.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, {"blocks.11.weight", "blocks.11.bias"})


class TestAdapters(unittest.TestCase):
    def setUp(self):
        self.rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, self.rng)
        torch.manual_seed(1028)
        self.x = torch.randn(8, 3, 2, 2)
        self.y = torch.arange(len(self.x)) % 2
        self.support = [(self.x, self.y)]
        self.manifest = dict(
            known_class_ids=[7, 9],
            support_sample_ids=list(range(8)),
            samples={i: (str(i), i % 2) for i in range(8)},
        )

    def model(self, method):
        spec = yaml.safe_load((ROOT / "configs" / f"{method}.yaml").read_text())
        cfg = {**spec["training"], **spec["candidates"][f"{method}_0"]}
        if method == "ltc":
            cfg["initial_tau"] = spec["initial_tau"]["stanford_cars"]
        with patch("methods.base.VisualEncoder", TinyEncoder):
            return import_module(f"methods.{method}").Method(cfg, self.manifest)

    def test_five_visual_methods(self):
        for name in ("smile", "phe", "age", "ltc", "talon"):
            with self.subTest(name=name):
                model = self.model(name)
                self.assertIsInstance(model, OCDMethod)
                if name == "ltc":
                    with patch("methods.ltc.official"):
                        model.start_epoch()
                loss, _ = model.train_step(([self.x, self.x.flip(0)], self.y))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(torch.isfinite(model.encoder.last_block.weight.grad).all())
                self.assertNotIn("encoder.frozen.weight", model.offline_tensors())
                model.eval()
                with torch.no_grad():
                    model.initialize(self.support)
                    prediction = model.predict(self.x[:1])
                    self.assertGreaterEqual(prediction, 0)
                    model.update(self.x[:1], prediction)
                if name == "phe":
                    self.assertEqual(model.n_proto, 4)
                    self.assertEqual(model.distance, separation(model.cfg["hash_bits"], 2))
                if name == "age":
                    self.assertLessEqual(model.effective_pca, len(self.x) - 1)
                if name == "talon":
                    self.assertEqual(len(model.labels), 1)
                    model.flush()
                    self.assertFalse(model.labels)

    def test_ltc_visual_and_checkpoint(self):
        model = self.model("ltc")
        self.assertEqual(set(model(self.x)), {"v", "logits"})
        self.assertAlmostEqual(float(model.tau), 0.6)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "offline.pt"
            model.save_checkpoint(path)
            model.tau.fill_(0.1)
            model.online = torch.ones(1)
            model.load_checkpoint(path)
            self.assertAlmostEqual(float(model.tau), 0.6)
            self.assertIsNone(model.online)

    def test_zero_magnitude_limit(self):
        model = self.model("smile").eval()
        with torch.no_grad():
            model.head.variance.weight.zero_()
            sign, embedding = model.branches(self.x)
        torch.testing.assert_close(embedding, sign / model.cfg["smooth_tau"])
