"""Prediction service: holds the model in memory and can hot-reload it after retraining."""
import threading
import time

import numpy as np

from . import config
from .model import load_class_names, load_model, read_metadata
from .preprocessing import load_image


class ModelService:
    def __init__(self):
        self._lock = threading.RLock()
        self.model = None
        self.class_names = []
        self.loaded_at = None
        self.load()

    def load(self):
        with self._lock:
            self.model = load_model()
            self.class_names = load_class_names()
            self.loaded_at = time.time()
            # warm-up so the first real request is fast
            self.model(np.zeros((1, *config.IMG_SIZE, 3), dtype="float32"), training=False)

    def version(self):
        return read_metadata().get("version", 1)

    def predict(self, image, top_k=3):
        """`image`: raw bytes or a file path. Returns the top class + top-k probabilities."""
        arr = load_image(image)[None, ...]
        with self._lock:
            probs = self.model(arr, training=False).numpy()[0]
        order = np.argsort(probs)[::-1]
        return {
            "class": self.class_names[order[0]],
            "confidence": float(probs[order[0]]),
            "top_k": [{"class": self.class_names[i], "confidence": float(probs[i])}
                      for i in order[:top_k]],
        }
