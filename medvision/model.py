"""Small CNN used for PathMNIST image classification."""
from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def build_cnn(input_shape, n_classes: int):
    """Build a CNN whose last convolution is named for Grad-CAM."""
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")

    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs
    for block, filters in enumerate((32, 64, 128), start=1):
        x = layers.Conv2D(
            filters, 3, padding="same", use_bias=False,
            name=f"block_{block}_conv1",
        )(x)
        x = layers.BatchNormalization(name=f"block_{block}_bn")(x)
        x = layers.Activation("relu", name=f"block_{block}_relu")(x)
        conv2_name = "last_conv" if block == 3 else f"block_{block}_conv2"
        x = layers.Conv2D(
            filters, 3, padding="same", activation="relu", name=conv2_name,
        )(x)
        x = layers.MaxPooling2D(name=f"block_{block}_pool")(x)
        x = layers.Dropout(0.25, name=f"block_{block}_dropout")(x)

    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = layers.Dense(128, activation="relu", name="dense")(x)
    x = layers.Dropout(0.4, name="head_dropout")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="class_probabilities")(x)

    model = keras.Model(inputs, outputs, name="medvision_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
