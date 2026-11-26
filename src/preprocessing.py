"""Image loading / preprocessing helpers.

Pixel scaling to [-1, 1] happens INSIDE the saved model (Rescaling layer), so
everything here keeps raw 0-255 pixel values.
"""
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image

from . import config


def load_image(source) -> np.ndarray:
    """Path or raw bytes -> float32 array of shape (224, 224, 3), values 0-255."""
    if isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)
    img = img.convert("RGB").resize(config.IMG_SIZE)
    return np.asarray(img, dtype=np.float32)


def is_valid_image(data: bytes) -> bool:
    try:
        Image.open(io.BytesIO(data)).verify()
        return True
    except Exception:
        return False


def list_images(directory, classes=None):
    """Return [(path, label)] for a folder-per-class directory."""
    directory = Path(directory)
    items = []
    if not directory.exists():
        return items
    for cls_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        if classes is not None and cls_dir.name not in classes:
            continue
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in config.IMAGE_EXTS:
                items.append((f, cls_dir.name))
    return items


def sample_replay(files_labels, per_class, seed=config.SEED):
    """Keep at most `per_class` images of each class (replay buffer of old data)."""
    rng = random.Random(seed)
    by_cls = {}
    for p, l in files_labels:
        by_cls.setdefault(l, []).append((p, l))
    out = []
    for items in by_cls.values():
        rng.shuffle(items)
        out.extend(items[:per_class])
    return out


def build_dataset(files_labels, class_names, training=False, batch_size=config.BATCH_SIZE):
    """tf.data pipeline from (path, label) pairs. Labels are one-hot."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    n = len(class_names)
    paths = [str(p) for p, _ in files_labels]
    idx = [class_names.index(l) for _, l in files_labels]
    ds = tf.data.Dataset.from_tensor_slices((paths, idx))
    if training:
        ds = ds.shuffle(max(len(paths), 1), seed=config.SEED)

    def _load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, config.IMG_SIZE)
        img.set_shape((*config.IMG_SIZE, 3))
        return img, tf.one_hot(label, n)

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)

    if training:
        augment = keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomBrightness(0.2),
            layers.RandomContrast(0.2),
        ])
        ds = ds.map(lambda x, y: (augment(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
