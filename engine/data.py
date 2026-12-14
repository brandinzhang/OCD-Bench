import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from datasets.registry import Samples


class Views:
    def __init__(self, transform, count):
        self.transform, self.count = transform, count

    def __call__(self, image):
        return tuple(self.transform(image) for _ in range(self.count))


def make_transforms(cfg):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    size = cfg["resolution"]
    resize = T.Resize(round(size / 0.875), interpolation=T.InterpolationMode.BICUBIC)
    end = [T.ToTensor(), T.Normalize(mean, std)]
    train = T.Compose([resize, T.RandomCrop(size), T.RandomHorizontalFlip(), *end])
    test = T.Compose([resize, T.CenterCrop(size), *end])
    return Views(train, 1 if cfg["method"] == "phe" else 2), test


def support_pools(cfg, manifest):
    ids = manifest["support_sample_ids"]
    if cfg["method"] != "age":
        return ids, ids
    rng = np.random.RandomState(cfg["seed"])
    pool, cal = [], []
    by_class = [[] for _ in manifest["known_class_ids"]]
    for sample_id in ids:
        by_class[manifest["samples"][sample_id][1]].append(sample_id)
    for group in by_class:
        if len(group) < 2:
            raise ValueError("AGE requires at least two support samples per known class")
        rng.shuffle(group)
        n = min(len(group) - 1, max(1, round(cfg["calibration_ratio"] * len(group))))
        cal.extend(group[:n])
        pool.extend(group[n:])
    return pool, cal


def loaders(cfg, manifest, root, workers=4):
    aug, test = make_transforms(cfg)
    train, cal = support_pools(cfg, manifest)

    def loader(ids, transform, shuffle):
        return DataLoader(
            Samples(root, manifest, ids, transform, True),
            batch_size=cfg["batch_size"],
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=False,
            drop_last=shuffle and len(ids) % cfg["batch_size"] == 1,
        )

    return loader(train, aug, True), loader(cal, test, False), test
