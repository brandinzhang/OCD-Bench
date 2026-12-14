import importlib
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from timm.scheduler.cosine_lr import CosineLRScheduler
from torch.utils.tensorboard import SummaryWriter

from datasets.registry import digest, open_manifest
from evaluation.evaluator import replay, write_scores
from methods.base import atomic_save
from .config import ROOT, configuration, training_key
from .data import loaders
from .early_stopping import EarlyStopping
from .streaming import stream


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_folder(root, method, dataset, stage, name, seed):
    return Path(root) / stage / dataset / method / name / f"seed_{seed}"


def model_for(cfg, manifest):
    support = manifest["support_sample_ids"]
    context = dict(
        dataset_name=manifest["dataset_name"],
        known_class_ids=manifest["known_class_ids"],
        support_sample_ids=support,
        samples={i: manifest["samples"][i] for i in support},
    )
    return importlib.import_module("methods." + cfg["method"]).Method(cfg, context).cuda()


def make_scheduler(name, optimizer, cfg):
    if name in ("talon", "phe", "ltc"):
        return CosineLRScheduler(
            optimizer,
            t_initial=cfg["max_epochs"],
            warmup_t=50 if name == "talon" else 5,
            warmup_lr_init=0.0001,
            lr_min=0 if name == "talon" else 0.00001,
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, cfg["max_epochs"], eta_min=cfg["lr"] * 0.001
    )


def fit_epoch(model, train, optimizer, scheduler, scaler, ema, cfg, epoch):
    """Train on support images only. Evaluation is handled by a fresh model."""
    method = cfg["method"]
    model.epoch = epoch
    model.train()
    if hasattr(model, "start_epoch"):
        model.start_epoch()
    losses = {}
    samples = 0
    for views, labels in train:
        batch = (
            [x.to(model.device, non_blocking=True) for x in views],
            labels.to(model.device, non_blocking=True),
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(model.device.type, enabled=model.device.type == "cuda"):
            loss, parts = model.train_step(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at epoch {epoch}")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            with torch.no_grad():
                current = model.state_dict()
                for n, v in ema.items():
                    if v.is_floating_point():
                        v.lerp_(current[n].detach(), 1 - cfg["ema_decay"])
                    else:
                        v.copy_(current[n])
        for name, val in dict(loss=loss, **parts).items():
            losses[name] = losses.get(name, 0.0) + float(val.detach()) * len(labels)
        samples += len(labels)
    if hasattr(model, "finish_epoch"):
        model.finish_epoch(train)
    lr = optimizer.param_groups[0]["lr"]
    if isinstance(scheduler, CosineLRScheduler):
        scheduler.step(epoch)
    else:
        scheduler.step()
    return lr, {name: value / samples for name, value in losses.items()}


def run(method, dataset, ids, seed, stage, results, selection=None, workers=4):
    """Fit one offline trajectory. Each online setting evaluates its own fresh clone."""
    if stage == "validation" and seed != 1028:
        raise ValueError("Validation uses seed 1028")
    if stage == "final" and (not selection or ids != [selection["config_id"]]):
        raise ValueError("Expected the locked validation winner")
    manifest = open_manifest(ROOT / "datasets", dataset, stage, seed)
    configs = {i: configuration(method, dataset, i, seed, stage, workers) for i in ids}
    cfg = next(iter(configs.values()))
    key = training_key(cfg, manifest)
    if any(training_key(c, manifest) != key for c in configs.values()):
        raise ValueError("Incompatible training fingerprints")
    if stage == "final":
        if not 1 <= selection["best_epoch"] <= cfg["max_epochs"]:
            raise ValueError("Invalid training horizon")
        for c in configs.values():
            c["selection"] = selection
    folders = {i: run_folder(results, method, dataset, stage, i, seed) for i in ids}
    finished = []
    for i, folder in folders.items():
        (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        p = folder / "config.yaml"
        if p.exists() and yaml.safe_load(p.read_text()) != configs[i]:
            raise ValueError(f"output collision with another configuration: {folder}")
        p.write_text(yaml.safe_dump(configs[i], sort_keys=False))
        if (folder / "completed.json").exists():
            marker = json.loads((folder / "completed.json").read_text())
            if marker["training_key"] != key:
                raise ValueError("completed run has a different fingerprint")
            finished.append(i)
    if len(finished) == len(ids):
        print("Already completed", method, dataset, seed, *ids, flush=True)
        return
    # Include cohort membership and monitoring protocol in the resume key.
    cohort = digest([key, sorted(ids), stage, selection])[:24]
    state_path = Path(results) / ".resume" / (cohort + ".pt")
    seed_all(seed)
    model = model_for(cfg, manifest)
    train, support, test = loaders(cfg, manifest, ROOT / "datasets", workers)
    optimizer = model.configure_optimizer()
    scheduler = make_scheduler(method, optimizer, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=model.device.type == "cuda")
    states = {i: EarlyStopping(min_epochs=50 if method == "talon" else 20) for i in ids}
    last_epoch = 0
    history = {i: [] for i in ids}
    ema = None
    if method == "phe":
        tracked = set(model.offline_tensors())
        ema = {n: t.detach().clone() for n, t in model.state_dict().items() if n in tracked}
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_tensors(state["offline"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        last_epoch = state["epoch"]
        states = {k: EarlyStopping(**s) for k, s in state["states"].items()}
        history = state["history"]
        if state["ema"] is not None:
            ema = {k: v.to(model.device) for k, v in state["ema"].items()}
        del state
    elif hasattr(model, "initialize_training"):
        model.initialize_training(support)
    max_epoch = selection["best_epoch"] if stage == "final" else cfg["max_epochs"]
    writers = {
        i: SummaryWriter(str(f / "tb"), purge_step=last_epoch + 1) for i, f in folders.items()
    }
    try:
        for epoch in range(last_epoch + 1, max_epoch + 1):
            seed_all(seed + epoch)
            lr, losses = fit_epoch(model, train, optimizer, scheduler, scaler, ema, cfg, epoch)
            for i in ids:
                if states[i].stopped:
                    continue
                for name, val in losses.items():
                    writers[i].add_scalar("train/" + name, val, epoch)
                writers[i].add_scalar("train/lr", lr, epoch)
                with (folders[i] / "train.log").open("a") as f:
                    f.write(f"epoch={epoch} train_loss={losses['loss']:.7f} lr={lr:.8g}\n")
            evaluate = (stage == "final" and epoch == max_epoch) or (
                stage == "validation" and (epoch % 5 == 0 or epoch == max_epoch)
            )
            if evaluate:
                snapshot = model.offline_tensors()
                for i, c in configs.items():
                    s = states[i]
                    if s.stopped:
                        continue
                    # New network, model buffers, prototypes and TTA optimizer per stream.
                    seed_all(seed)
                    clone = model_for(c, manifest)
                    clone.load_tensors(snapshot)
                    folder = folders[i]
                    path = folder / "predictions.latest.jsonl"
                    online = stream(clone, manifest, support, test, ROOT / "datasets", path)
                    metrics, curve = replay(manifest, path, 1)
                    improved = stage == "final" or s.observe(epoch, float(metrics["aauc_h"]))
                    if stage == "validation":
                        history[i].append(dict(epoch=epoch, **metrics))
                        write_json(folder / "validation_history.json", history[i])
                        for metric in (
                            "aauc_h",
                            "f_old",
                            "b3_f1",
                            "k2n",
                            "n2k",
                            "num_novel_clusters",
                        ):
                            writers[i].add_scalar("val/" + metric, metrics[metric], epoch)
                    if improved:
                        os.replace(path, folder / "predictions.jsonl")
                        write_scores(folder, metrics, curve)
                        atomic_save(snapshot, folder / "checkpoints/best.pt")
                        write_json(
                            folder / "online.json",
                            dict(
                                **online,
                                epoch=epoch,
                                training_key=key,
                                manifest_sha256=manifest["manifest_sha256"],
                            ),
                        )
                    else:
                        path.unlink(missing_ok=True)
                    del clone
            atomic_save(
                dict(
                    offline=model.offline_tensors(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    scaler=scaler.state_dict(),
                    ema=ema,
                    epoch=epoch,
                    states={i: asdict(v) for i, v in states.items()},
                    history=history,
                ),
                state_path,
            )
            print(method, dataset, stage, f"epoch {epoch}/{max_epoch}", flush=True)
            if stage == "validation" and all(s.stopped for s in states.values()):
                break
        for i, folder in folders.items():
            write_json(
                folder / "completed.json",
                dict(
                    stage=stage,
                    training_key=key,
                    config_id=i,
                    manifest_sha256=manifest["manifest_sha256"],
                    implementation_sha256=cfg["implementation_sha256"],
                    best_epoch=states[i].best_epoch if stage == "validation" else max_epoch,
                    best_score=states[i].best_score if stage == "validation" else None,
                ),
            )
        state_path.unlink(missing_ok=True)
    finally:
        for w in writers.values():
            w.close()
