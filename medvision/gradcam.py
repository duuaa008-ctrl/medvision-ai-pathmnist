"""Grad-CAM heatmaps for reviewing CNN attention patterns.

These maps are visualizations of model activations, not clinical explanations.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


def _resolve_conv_layer(model, layer_name: str | None = None):
    if layer_name:
        try:
            layer = model.get_layer(layer_name)
        except ValueError as exc:
            raise ValueError(f"Model has no layer named {layer_name!r}") from exc
        if not isinstance(layer, tf.keras.layers.Conv2D):
            raise ValueError(f"Layer {layer_name!r} is not a Conv2D layer")
        return layer

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    raise ValueError("Grad-CAM requires at least one Conv2D layer")


def make_gradcam_heatmap(image, model, class_index: int | None = None,
                         layer_name: str | None = None) -> np.ndarray:
    """Return a normalized 2D Grad-CAM map for one RGB image in [0, 1]."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if not np.isfinite(image).all():
        raise ValueError("image contains non-finite pixel values")

    conv_layer = _resolve_conv_layer(model, layer_name)
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output],
    )
    image_batch = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch, training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]).numpy())
        if not 0 <= int(class_index) < int(predictions.shape[-1]):
            raise ValueError("class_index is outside the model output range")
        class_score = predictions[:, int(class_index)]

    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise RuntimeError("Could not compute Grad-CAM gradients for this model")

    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * channel_weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (image.shape[0], image.shape[1]),
        method="bilinear",
    )[..., 0]
    peak = tf.reduce_max(heatmap)
    heatmap = tf.where(peak > 0.0, heatmap / tf.maximum(peak, 1e-8), tf.zeros_like(heatmap))
    return np.asarray(heatmap.numpy(), dtype=np.float32)


def overlay_gradcam(image, heatmap, alpha: float = 0.42) -> np.ndarray:
    """Blend a normalized heatmap with an RGB image; returns RGB floats in [0, 1]."""
    image = np.asarray(image, dtype=np.float32)
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if heatmap.shape != image.shape[:2]:
        raise ValueError("heatmap and image spatial dimensions must match")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    colored = plt.get_cmap("turbo")(np.clip(heatmap, 0.0, 1.0))[..., :3]
    return np.clip((1.0 - alpha) * image + alpha * colored, 0.0, 1.0)


def save_gradcam_grid(model, images, y_true, y_pred, names, out_path,
                      max_examples: int = 6) -> str | None:
    """Save correct and incorrect test examples with Grad-CAM overlays."""
    images = np.asarray(images, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=int).reshape(-1)
    if len(images) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("images, y_true, and y_pred must have equal lengths")
    if max_examples < 1:
        raise ValueError("max_examples must be at least 1")
    if len(images) == 0:
        return None

    correct = np.flatnonzero(y_true == y_pred)
    incorrect = np.flatnonzero(y_true != y_pred)
    half = max_examples // 2
    proposed = list(correct[:half]) + list(incorrect[:max_examples - half])
    if len(proposed) < max_examples:
        proposed.extend(correct[half:])
        proposed.extend(incorrect[max_examples - half:])
    indices = list(dict.fromkeys(proposed))[:max_examples]

    fig, axes = plt.subplots(
        2, len(indices), squeeze=False,
        figsize=(max(8, 2.4 * len(indices)), 5.4),
    )
    for col, index in enumerate(indices):
        image = np.clip(images[index], 0.0, 1.0)
        heatmap = make_gradcam_heatmap(image, model, class_index=int(y_pred[index]))
        overlay = overlay_gradcam(image, heatmap)
        true_name = names[int(y_true[index])]
        pred_name = names[int(y_pred[index])]
        axes[0, col].imshow(image)
        axes[0, col].set_title(f"True: {true_name}\nPred: {pred_name}", fontsize=7)
        axes[1, col].imshow(overlay)
        axes[1, col].set_title("Grad-CAM overlay", fontsize=8)
        axes[0, col].axis("off")
        axes[1, col].axis("off")

    fig.suptitle("Grad-CAM highlights class-relevant regions; it is not a clinical explanation")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
