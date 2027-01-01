"""Train and evaluate MedVision on PathMNIST.

Real-data run: python -m medvision.train --epochs 20 --size 28
Offline pipeline smoke run: python -m medvision.train --synthetic --epochs 2
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .data import load_pathmnist, make_synthetic
from .evaluate import evaluate
from .model import build_cnn

SEED = 42
COLOR_JITTER = {
    "brightness_max_delta": 0.08,
    "contrast_range": [0.80, 1.20],
    "saturation_range": [0.80, 1.20],
    "hue_max_delta": 0.025,
}


def balanced_class_weights(y, n_classes: int) -> dict[int, float]:
    """Return inverse-frequency weights with mean weight approximately one."""
    labels = np.asarray(y, dtype=int).reshape(-1)
    if labels.size == 0:
        raise ValueError("Cannot compute class weights from an empty label array")
    if n_classes < 2 or labels.min() < 0 or labels.max() >= n_classes:
        raise ValueError("Labels must be integers in the range [0, n_classes)")
    counts = np.bincount(labels, minlength=n_classes)
    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"Training data is missing classes: {missing}")
    total = int(labels.size)
    return {
        class_id: float(total / (n_classes * int(counts[class_id])))
        for class_id in range(n_classes)
    }


def _augment_one(image, label):
    """Apply training-only flips, quarter-turn rotation, and color jitter."""
    image = tf.cast(image, tf.float32)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    turns = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=turns)
    image = tf.image.random_brightness(image, max_delta=COLOR_JITTER["brightness_max_delta"])
    image = tf.image.random_contrast(
        image, lower=COLOR_JITTER["contrast_range"][0],
        upper=COLOR_JITTER["contrast_range"][1],
    )
    image = tf.image.random_saturation(
        image, lower=COLOR_JITTER["saturation_range"][0],
        upper=COLOR_JITTER["saturation_range"][1],
    )
    image = tf.image.random_hue(image, max_delta=COLOR_JITTER["hue_max_delta"])
    return tf.clip_by_value(image, 0.0, 1.0), label


def make_dataset(X, y, batch_size: int, training: bool, seed: int = SEED,
                 sample_weights=None, augment: bool | None = None):
    """Build training/evaluation batches; shuffling is independent of augmentation."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32).reshape(-1)
    if len(X) == 0 or len(X) != len(y):
        raise ValueError("X and y must contain the same non-empty split")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if augment is None:
        augment = training
    if augment and not training:
        raise ValueError("Augmentation is only allowed for the training split")

    if sample_weights is None:
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
    else:
        weights = np.asarray(sample_weights, dtype=np.float32).reshape(-1)
        if len(weights) != len(y):
            raise ValueError("sample_weights must have one value per label")
        dataset = tf.data.Dataset.from_tensor_slices((X, y, weights))

    if training or sample_weights is not None:
        dataset = dataset.shuffle(
            buffer_size=min(len(y), 10000), seed=seed, reshuffle_each_iteration=True,
        )

    if training and augment:
        if sample_weights is None:
            dataset = dataset.map(_augment_one, num_parallel_calls=tf.data.AUTOTUNE)
        else:
            def augment_weighted(image, label, weight):
                image, label = _augment_one(image, label)
                return image, label, weight
            dataset = dataset.map(augment_weighted, num_parallel_calls=tf.data.AUTOTUNE)

    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate MedVision AI")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--size", type=int, default=28, help="PathMNIST image size: 28, 64, 128, or 224")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--out", default="models")
    parser.add_argument("--synthetic", action="store_true", help="Use fake data for a smoke run only")
    parser.add_argument(
        "--class-weight", choices=("balanced", "none"), default="balanced",
        help="Use inverse-frequency sample weights during training (default: balanced)",
    )
    parser.add_argument(
        "--no-augmentation", action="store_true",
        help="Disable training-only flips, rotations, and color jitter",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch < 1:
        parser.error("--batch must be at least 1")

    keras.utils.set_random_seed(SEED)
    data = make_synthetic() if args.synthetic else load_pathmnist(args.size)
    Xtr, ytr, Xva, yva, Xte, yte, names = data
    print(f"train {Xtr.shape}  val {Xva.shape}  test {Xte.shape}  classes {len(names)}")

    weights = None
    sample_weights = None
    if args.class_weight == "balanced":
        weights = balanced_class_weights(ytr, len(names))
        sample_weights = np.asarray([weights[int(label)] for label in ytr], dtype=np.float32)
        print("balanced class weights:", {k: round(v, 3) for k, v in weights.items()})

    model = build_cnn(Xtr.shape[1:], len(names))
    train_ds = make_dataset(
        Xtr, ytr, args.batch, training=True,
        seed=SEED, sample_weights=sample_weights, augment=not args.no_augmentation,
    )
    val_ds = make_dataset(Xva, yva, args.batch, training=False)
    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=4, restore_best_weights=True, monitor="val_loss",
        ),
        keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
    ]
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs,
        callbacks=callbacks, verbose=2,
    )

    os.makedirs(args.out, exist_ok=True)
    model.save(os.path.join(args.out, "model.keras"))
    with open(os.path.join(args.out, "classes.json"), "w", encoding="utf-8") as fh:
        json.dump({"names": names, "size": int(Xtr.shape[1])}, fh, indent=2)
    config = {
        "dataset": "synthetic smoke data" if args.synthetic else "PathMNIST",
        "seed": SEED,
        "epochs_requested": int(args.epochs),
        "epochs_completed": int(len(history.history.get("loss", []))),
        "batch_size": int(args.batch),
        "image_size": int(Xtr.shape[1]),
        "class_weight": args.class_weight,
        "class_weights": weights,
        "augmentation_enabled": not args.no_augmentation,
        "augmentation": COLOR_JITTER,
        "rotation": "random 0, 90, 180, or 270 degree rotation per training image",
        "flip": "random horizontal and vertical flips on training images",
    }
    with open(os.path.join(args.out, "training_config.json"), "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, axis in zip(("loss", "accuracy"), axes):
        axis.plot(history.history[key], label="train")
        axis.plot(history.history["val_" + key], label="validation")
        axis.set_title(key)
        axis.set_xlabel("epoch")
        axis.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "training_curves.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    metrics = evaluate(model, Xte, yte, names, args.out)
    print(
        f"TEST accuracy {metrics['accuracy']:.3f} | "
        f"macro precision {metrics['macro_precision']:.3f} | "
        f"recall {metrics['macro_recall']:.3f} | F1 {metrics['macro_f1']:.3f}"
    )


if __name__ == "__main__":
    main()

