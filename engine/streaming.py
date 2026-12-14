"""Commit each prediction before updating state. Never pass a query target to a model."""

import json

import torch
from torch.utils.data import DataLoader

from datasets.registry import Samples, split_id


def stream(method, manifest, support_loader, transform, data_root, path):
    method.eval()
    method.reset_online_state()
    with torch.no_grad():
        method.initialize(support_loader)
    task = split_id(manifest)
    ids = manifest["stream_sample_ids"]
    final = manifest["stage"] == "final"
    if method.cfg["method"] == "sync":
        method.step_limit = len(ids) if final else None
    samples = Samples(data_root, manifest, ids, transform, False)
    loader = DataLoader(samples, batch_size=1, shuffle=False, num_workers=2, prefetch_factor=2)
    temp = path.with_suffix(".partial")
    with temp.open("w", buffering=1) as out, torch.no_grad():
        for step, image in enumerate(loader, 1):
            sample = image.to(method.device)
            with torch.autocast(method.device.type, enabled=method.device.type == "cuda"):
                prediction = int(method.predict(sample))
            row = dict(
                sample_id=ids[step - 1],
                step=step,
                prediction=prediction,
                split_id=task,
            )
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
            method.update(sample, prediction)
        if hasattr(method, "flush"):
            method.flush()
    temp.replace(path)
    used = getattr(method, "online_steps", 0)
    if method.cfg["method"] == "talon":
        batch = method.cfg["tta_batch_size"]
        used = (len(ids) + batch - 1) // batch
    if final and used > len(ids):
        raise RuntimeError("Final optimizer step budget exceeded")
    return dict(
        online_steps=used,
        step_limit=len(ids) if final else None,
        skipped_refits=getattr(method, "skipped_refits", 0),
    )
