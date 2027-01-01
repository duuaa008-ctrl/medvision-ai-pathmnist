import numpy as np
import tensorflow as tf

from medvision.data import make_synthetic
from medvision.evaluate import evaluate
from medvision.gradcam import make_gradcam_heatmap, overlay_gradcam
from medvision.model import build_cnn
from medvision.train import _augment_one, balanced_class_weights, make_dataset

def test_balanced_weights_favor_minority_class():
    weights = balanced_class_weights(np.array([0] * 8 + [1] * 2), n_classes=2)
    assert weights[1] > weights[0]
    assert np.isclose(np.mean([weights[0]] * 8 + [weights[1]] * 2), 1.0)

def test_color_rotation_augmentation_preserves_shape_and_range():
    image = tf.random.uniform((28, 28, 3), minval=0.0, maxval=1.0, seed=3)
    augmented, label = _augment_one(image, tf.constant(2, dtype=tf.int32))
    assert tuple(augmented.shape) == (28, 28, 3)
    assert 0.0 <= float(tf.reduce_min(augmented))
    assert float(tf.reduce_max(augmented)) <= 1.0
    assert int(label.numpy()) == 2

def test_training_without_augmentation_keeps_samples_intact():
    images = np.zeros((4, 28, 28, 3), dtype=np.float32)
    labels = np.arange(4, dtype=np.int32)
    for label in labels:
        images[label] = label / 4.0
    dataset = make_dataset(images, labels, batch_size=4, training=True, augment=False, seed=7)
    batch_images, batch_labels = next(iter(dataset))
    assert sorted(batch_labels.numpy().tolist()) == [0, 1, 2, 3]
    for image, label in zip(batch_images.numpy(), batch_labels.numpy()):
        assert np.allclose(image, float(label) / 4.0)

def test_gradcam_heatmap_shape_and_overlay():
    model = build_cnn((28, 28, 3), n_classes=4)
    image = np.random.default_rng(0).random((28, 28, 3), dtype=np.float32)
    heatmap = make_gradcam_heatmap(image, model)
    overlay = overlay_gradcam(image, heatmap)
    assert heatmap.shape == (28, 28)
    assert np.isfinite(heatmap).all()
    assert 0.0 <= float(heatmap.min()) <= float(heatmap.max()) <= 1.0
    assert overlay.shape == image.shape

def test_model_trains_and_evaluates_with_gradcam(tmp_path):
    Xtr, ytr, Xva, yva, Xte, yte, names = make_synthetic(n_per_class=30)
    model = build_cnn(Xtr.shape[1:], len(names))
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=1, batch_size=32, verbose=0)
    metrics = evaluate(model, Xte, yte, names, str(tmp_path))
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["test_samples"] == len(yte)
    assert (tmp_path / "confusion_matrix.png").exists()
    assert (tmp_path / "gradcam_examples.png").exists()
    assert set(["macro_precision", "macro_recall", "macro_f1"]) <= set(metrics)



