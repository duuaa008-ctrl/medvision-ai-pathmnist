"""Evaluation: report overall and per-class metrics, plus visual diagnostics."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from .gradcam import save_gradcam_grid


def evaluate(model, X, y, names, outdir="models"):
    os.makedirs(outdir, exist_ok=True)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=int).reshape(-1)
    if len(X) == 0 or len(X) != len(y):
        raise ValueError("X and y must contain the same non-empty test set")
    probs = model.predict(X, verbose=0)
    pred = np.asarray(probs).argmax(axis=1)

    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0,
    )
    report = classification_report(
        y, pred, labels=range(len(names)), target_names=names,
        output_dict=True, zero_division=0,
    )
    metrics = {
        "test_samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "per_class": report,
    }
    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    cm = confusion_matrix(y, pred, labels=range(len(names)))
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j, i, cm[i, j], ha="center", va="center", fontsize=7,
                color="white" if cmn[i, j] > 0.5 else "black",
            )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (held-out test set)")
    fig.colorbar(im, ax=ax, label="fraction of true class")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "confusion_matrix.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    wrong = np.flatnonzero(pred != y)[:12]
    if len(wrong):
        fig, axes = plt.subplots(2, 6, figsize=(12, 4.5))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, index in zip(axes.ravel(), wrong):
            ax.imshow(X[index])
            ax.set_title(
                f"true: {names[y[index]][:18]}\npred: {names[pred[index]][:18]}",
                fontsize=7,
            )
        fig.suptitle("Examples the model got wrong")
        fig.savefig(os.path.join(outdir, "errors.png"), dpi=160, bbox_inches="tight")
        plt.close(fig)

    save_gradcam_grid(
        model, X, y, pred, names,
        os.path.join(outdir, "gradcam_examples.png"),
        max_examples=6,
    )
    return metrics
