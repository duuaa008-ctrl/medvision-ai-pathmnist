"""Load a trained model and classify one image."""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image


def load(model_dir="models"):
    from tensorflow import keras
    model = keras.models.load_model(os.path.join(model_dir, "model.keras"))
    with open(os.path.join(model_dir, "classes.json")) as fh:
        meta = json.load(fh)
    return model, meta["names"], meta["size"]


def predict_image(model, names, size, image: Image.Image):
    img = image.convert("RGB").resize((size, size))
    x = np.asarray(img, dtype="float32")[None] / 255.0
    probs = model.predict(x, verbose=0)[0]
    order = np.argsort(probs)[::-1]
    return [(names[i], float(probs[i])) for i in order]
