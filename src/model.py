"""Model loading, evaluation, and retraining."""
import json
import shutil
import time
import uuid
from datetime import datetime, timezone

import numpy as np

from . import config
from .preprocessing import list_images, sample_replay, build_dataset


# ---------- small persistence helpers ----------
def load_class_names():
    with open(config.CLASSES_PATH) as f:
        return json.load(f)


def read_metadata():
    if config.METADATA_PATH.exists():
        with open(config.METADATA_PATH) as f:
            return json.load(f)
    return {"version": 1, "trained_at": None, "metrics": None, "history": []}


def write_metadata(meta):
    with open(config.METADATA_PATH, "w") as f:
        json.dump(meta, f, indent=2)


def load_model():
    from tensorflow import keras
    return keras.models.load_model(config.MODEL_PATH, compile=False)


# ---------- evaluation ----------
def evaluate(model, class_names):
    """Evaluate on data/test. Returns accuracy, weighted precision/recall/F1, loss."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    test_files = list_images(config.TEST_DIR, class_names)
    if not test_files:
        return None
    ds = build_dataset(test_files, class_names, training=False)
    probs = model.predict(ds, verbose=0)
    y_true = np.array([class_names.index(l) for _, l in test_files])
    y_pred = probs.argmax(axis=1)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-9, 1.0))))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "loss": loss, "n_test": int(len(y_true)),
    }


# ---------- retraining ----------
def count_pending():
    return len(list_images(config.NEW_DIR))


def retrain(progress=lambda msg: None):
    """Fine-tune the current model on new uploads (+ a replay sample of old data).

    Steps: load -> baseline eval -> fine-tune -> eval -> archive old model ->
    save new model -> fold new images into data/train -> update metadata.
    """
    from tensorflow import keras
    from sklearn.model_selection import train_test_split

    class_names = load_class_names()
    new_files = list_images(config.NEW_DIR, class_names)
    if not new_files:
        raise ValueError("No new images to train on. Upload some first.")

    progress(f"Found {len(new_files)} new images")
    old_files = sample_replay(list_images(config.TRAIN_DIR, class_names), config.REPLAY_PER_CLASS)
    all_files = new_files + old_files
    labels = [l for _, l in all_files]
    try:
        train_f, val_f = train_test_split(all_files, test_size=0.15, random_state=config.SEED, stratify=labels)
    except ValueError:  # a class too small to stratify
        train_f, val_f = train_test_split(all_files, test_size=0.15, random_state=config.SEED)

    model = load_model()
    progress("Evaluating current model (baseline)")
    before = evaluate(model, class_names)

    # unfreeze only the top of the backbone
    base = next((l for l in model.layers if isinstance(l, keras.Model)), None)
    if base is not None:
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(config.RETRAIN_LR),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    train_ds = build_dataset(train_f, class_names, training=True)
    val_ds = build_dataset(val_f, class_names, training=False)

    class Progress(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            progress(f"Epoch {epoch + 1}/{config.RETRAIN_EPOCHS}: "
                     f"val_acc={logs.get('val_accuracy', 0):.3f}")

    progress(f"Training on {len(train_f)} images ({len(new_files)} new + replay)")
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=config.RETRAIN_EPOCHS, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                       restore_best_weights=True),
                         Progress()])
    train_seconds = time.time() - t0

    progress("Evaluating retrained model")
    after = evaluate(model, class_names)

    # archive old model, save new one
    meta = read_metadata()
    config.ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    if config.MODEL_PATH.exists():
        shutil.copy(config.MODEL_PATH, config.ARCHIVE_DIR / f"tomato_model_v{meta['version']}.h5")
    model.save(config.MODEL_PATH)

    # fold new images into the training set so they are never counted twice
    for p, l in new_files:
        dest_dir = config.TRAIN_DIR / l
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dest_dir / f"new_{uuid.uuid4().hex[:8]}{p.suffix.lower()}"))

    entry = {
        "version": meta["version"] + 1,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_new_images": len(new_files),
        "train_seconds": round(train_seconds, 1),
        "accuracy_before": before["accuracy"] if before else None,
        "accuracy_after": after["accuracy"] if after else None,
    }
    meta.update({"version": entry["version"], "trained_at": entry["trained_at"],
                 "metrics": after, "history": meta.get("history", []) + [entry]})
    write_metadata(meta)
    progress("Done")
    return entry
