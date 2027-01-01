"""Data loading. Default dataset: PathMNIST from the MedMNIST collection.

PathMNIST = colorectal cancer histology patches, 9 tissue classes. Training/validation
images come from one clinical centre and the TEST images from a different one, which
gives a fairer estimate of generalization than a random split.
Always read the dataset's licence and documentation at https://medmnist.com before use.
"""
from __future__ import annotations

import numpy as np


def load_pathmnist(size: int = 28):
    import medmnist
    from medmnist import INFO

    info = INFO["pathmnist"]
    cls = getattr(medmnist, info["python_class"])
    parts = [cls(split=s, download=True, size=size) for s in ("train", "val", "test")]
    X = [p.imgs.astype("float32") / 255.0 for p in parts]
    y = [p.labels.ravel().astype(int) for p in parts]
    names = [info["label"][str(i)] for i in range(len(info["label"]))]
    return X[0], y[0], X[1], y[1], X[2], y[2], names


def make_synthetic(n_per_class=120, n_classes=4, size=28, seed=0):
    """Tiny fake image dataset (class-specific coloured patterns) for smoke tests only."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        for _ in range(n_per_class):
            img = rng.normal(0.4, 0.08, (size, size, 3))
            r = rng.integers(4, size - 12)
            col = rng.integers(4, size - 12)
            img[r:r + 8, col:col + 8, c % 3] += 0.4
            if c >= 3:
                img[:, :, :] += 0.15
            X.append(np.clip(img, 0, 1))
            y.append(c)
    X, y = np.array(X, dtype="float32"), np.array(y)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    n = len(X)
    a, b = int(n * 0.6), int(n * 0.8)
    names = [f"class_{i}" for i in range(n_classes)]
    return X[:a], y[:a], X[a:b], y[a:b], X[b:], y[b:], names
