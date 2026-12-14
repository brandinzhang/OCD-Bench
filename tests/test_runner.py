"""Exercise checkpoint recovery, causal output and replay on a tiny CPU fixture."""

import json

import pytest
import torch
from torch import nn

import datasets.registry
from engine import trainer, config, streaming
from evaluation.evaluator import replay
from leaderboard import local_rows, index
from methods import base, smile


class TinyEncoder(nn.Module):
    width = 8

    def __init__(self, cfg):
        super().__init__()
        self.last_block = nn.Linear(4, 8)

    def forward(self, x):
        return self.last_block(x)


def test_resume_and_replay_without_downloads(tmp_path, monkeypatch):
    doc = dict(
        dataset_name="cifar10",
        stage="final",
        known_class_ids=[0, 1],
        support_sample_ids=["a", "b"],
        stream_sample_ids=["c", "d", "e"],
        samples={k: [k, i] for k, i in zip("abcde", [0, 1, 0, 2, 1])},
        seed=1028,
        protocol="fair-v1",
    )
    image = torch.arange(16, dtype=torch.float32).view(4, 4) / 8
    labels = torch.tensor([0, 1, 0, 1])
    monkeypatch.setattr(config, "assets", lambda method: {})
    monkeypatch.setattr(trainer, "open_manifest", lambda *args: doc)
    monkeypatch.setattr(base, "VisualEncoder", TinyEncoder)
    monkeypatch.setattr(trainer, "model_for", lambda cfg, manifest: smile.Method(cfg, manifest))
    monkeypatch.setattr(
        trainer,
        "loaders",
        lambda *args: ([([image, image.flip(1)], labels)], [(image, labels)], None),
    )

    def queries(root, manifest, ids, transform, labelled):
        assert not labelled and ids == doc["stream_sample_ids"]
        return image[:3]

    monkeypatch.setattr(streaming, "Samples", queries)
    monkeypatch.setattr(streaming, "DataLoader", lambda xs, **kw: xs.split(1))
    args = (
        "smile",
        "cifar10",
        ["smile_0"],
        1028,
        "final",
        tmp_path,
        {"config_id": "smile_0", "best_epoch": 2},
    )
    train = smile.Method.train_step

    def interrupt(model, batch):
        if model.epoch == 2:
            raise InterruptedError
        return train(model, batch)

    monkeypatch.setattr(smile.Method, "train_step", interrupt)
    with pytest.raises(InterruptedError):
        trainer.run(*args)
    monkeypatch.setattr(smile.Method, "train_step", train)
    trainer.run(*args)
    trainer.run(*args)
    output = tmp_path / "final/cifar10/smile/smile_0/seed_1028"
    scores, _ = replay(doc, output / "predictions.jsonl")
    assert scores == json.loads((output / "metrics.json").read_text())
    logs = (output / "train.log").read_text().splitlines()
    assert len(logs) == 2
    for line in logs:
        assert [v.split("=")[0] for v in line.split()] == ["epoch", "train_loss", "lr"]
    online = json.loads((output / "online.json").read_text())
    assert online["online_steps"] == 0 and online["step_limit"] == 3

    monkeypatch.setattr(datasets.registry, "open_manifest", lambda *args: doc)
    local = index(local_rows(tmp_path), complete=False)
    assert local["smile", "cifar10", 1028]["aauc_h"] == pytest.approx(scores["aauc_h"] * 100)
    online["split_id"] = "different-split"
    (output / "online.json").write_text(json.dumps(online))
    with pytest.raises(ValueError, match="metadata mismatch"):
        list(local_rows(tmp_path))
