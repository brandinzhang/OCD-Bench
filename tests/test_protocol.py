"""Invariants of the release, independent of the external images and checkpoints."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from datasets.registry import open_manifest, DATASETS
from engine.config import ROOT, SEEDS, groups, published_selection
from engine.early_stopping import EarlyStopping
from evaluation.evaluator import replay, score
from leaderboard import csv_rows, index, scores


@pytest.mark.parametrize("interval", [1, 10, 100, 999])
def test_union_integrals(interval):
    rng = np.random.RandomState(77)
    y, p = rng.randint(0, 7, 123), rng.randint(0, 11, 123)
    result, curve = score(y, p, 3, interval)
    areas = np.zeros(2)
    last = 0
    for step, *_ in curve:
        a, b = y[:step], p[:step]
        table = np.zeros((4, 8), dtype=int)
        both = (a >= 3) & (b >= 3)
        np.add.at(table, (a[both] - 3, b[both] - 3), 1)
        old = np.count_nonzero((a < 3) & (a == b)) / max(1, np.count_nonzero((a < 3) | (b < 3)))
        new = table[linear_sum_assignment(-table)].sum() / max(
            1, np.count_nonzero((a >= 3) | (b >= 3))
        )
        areas += (step - last) * np.array([old, new])
        last = step
    assert last == len(y)
    assert [result["aauc_old"], result["aauc_new"]] == pytest.approx(areas / last)


def test_semantic_ids_and_routing():
    metrics, _ = score([0, 1, 2, 2], [1, 0, 2, 2], 2)
    assert metrics["strict_all"] == 1 and metrics["f_old"] == 0 and metrics["aauc_h"] == 0
    metrics, _ = score([0, 0, 2, 2], [0, 2, 0, 2], 1)
    assert metrics["k2n"] == metrics["n2k"] == 0.5
    assert metrics["b3_precision"] == pytest.approx(1 / 6)
    assert metrics["b3_recall"] == pytest.approx(1 / 6)


def test_early_stop_tracks_sub_delta_improvement():
    state = EarlyStopping()
    for epoch, value in zip((5, 10, 15, 20, 25), (0.4, 0.401, 0.401, 0.4005, 0.399)):
        state.observe(epoch, value)
    assert state.stopped and state.best_epoch == 10 and state.patience_reference == 0.4
    assert state.best_score == 0.401


def test_replay_rejects_reordering(tmp_path):
    doc = dict(
        stream_sample_ids=["first"],
        samples={"first": ["img", 0]},
        dataset_name="cifar10",
        protocol="fair-v1",
        seed=1028,
        stage="final",
        known_class_ids=[0],
    )
    p = tmp_path / "predictions.jsonl"
    p.write_text(json.dumps(dict(sample_id="other", step=1, prediction=0)))
    with pytest.raises(ValueError):
        replay(doc, p)


def test_published_tables_and_selections():
    rows = csv_rows("runs.csv")
    assert len(rows) == 126 and len(csv_rows("search.csv")) == 210
    values = index(rows)
    for lang, zh in [("README.md", True), ("README.en.md", False)]:
        page = (ROOT / lang).read_text()
        assert all(scores(values, k, zh) in page for k in ("aauc_h", "aauc_avg"))
    cohorts = {(r["method"], r["dataset"]) for r in rows}
    assert len(cohorts) == 42
    assert sum(len(groups(method)) for method, _ in cohorts) == 133
    for method, dataset in cohorts:
        fits = [r for r in rows if (r["method"], r["dataset"]) == (method, dataset)]
        assert {int(r["seed"]) for r in fits} == set(SEEDS)
        best = published_selection(method, dataset)
        assert all(
            (r["config_id"], int(r["epoch"])) == (best["config_id"], best["best_epoch"])
            for r in fits
        )


@pytest.mark.parametrize("dataset", DATASETS)
def test_language_rows_and_seed_manifests(dataset):
    from methods.sync import language_features

    for stage, seed in [("validation", 1028), *(("final", s) for s in SEEDS)]:
        m = open_manifest(ROOT / "datasets", dataset, stage, seed)
        known = m["known_class_ids"]
        vectors = language_features(dataset, stage, known)
        assert vectors.shape == (len(known), 384) and vectors.isfinite().all()
        if stage == "final":
            records = [
                r
                for r in csv_rows("runs.csv")
                if r["dataset"] == dataset and int(r["seed"]) == seed
            ]
        else:
            records = [r for r in csv_rows("search.csv") if r["dataset"] == dataset]
        assert {r["method"] for r in records} == {"smile", "phe", "sync", "age", "ltc", "talon"}
        if stage == "final":
            assert {int(r["step_limit"]) for r in records} == {len(m["stream_sample_ids"])}
        else:
            assert len(records) == 30


def test_sync_skips_only_unaffordable_refits(monkeypatch):
    import torch
    from methods import sync

    monkeypatch.setattr(sync, "align", lambda online, *args: online)
    model = SimpleNamespace(
        known=80,
        online=torch.zeros(80, 1),
        centers=torch.zeros(80, 1),
        point=torch.zeros(1, 1),
        threshold=torch.zeros(80),
        nearest=0,
        covariance_ids=[],
        cov_rng=SimpleNamespace(randrange=lambda n: 0),
        factors=None,
        cfg={},
        rng=None,
        update_every=6,
        update_epochs=10,
        step_limit=30000,
        online_steps=0,
        realignments=0,
        skipped_refits=0,
    )
    for _ in range(132):
        sync.Method.update(model, None, len(model.online))
    assert (model.online_steps, model.realignments, model.skipped_refits) == (28600, 20, 2)
    assert len(model.online) == len(model.threshold) == 212
