"""FastAPI backend: predict, bulk upload, retrain, health/uptime, data insights."""
import threading
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src import config
from src.model import count_pending, read_metadata, retrain
from src.preprocessing import is_valid_image, list_images, load_image
from src.prediction import ModelService

START_TIME = time.time()
app = FastAPI(title="Tomato Leaf Disease API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

service = ModelService()
_state_lock = threading.Lock()
retrain_state = {"status": "idle", "started_at": None, "finished_at": None,
                 "log": [], "result": None, "error": None, "trigger": None}


# ---------------- health / info ----------------
@app.get("/health")
def health():
    meta = read_metadata()
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "model_version": service.version(),
        "model_trained_at": meta.get("trained_at"),
        "metrics": meta.get("metrics"),
        "pending_images": count_pending(),
        "auto_retrain_threshold": config.AUTO_RETRAIN_THRESHOLD,
        "retrain_status": retrain_state["status"],
    }


@app.get("/classes")
def classes():
    return {"classes": service.class_names}


# ---------------- prediction ----------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {config.MAX_UPLOAD_MB} MB")
    if not is_valid_image(data):
        raise HTTPException(400, "Not a valid image file")
    result = service.predict(data)
    result["model_version"] = service.version()
    return result


# ---------------- bulk upload + retraining ----------------
@app.post("/upload")
async def upload(files: list[UploadFile] = File(...), label: str = Form(...)):
    """Upload many images of ONE class (label) to be used for retraining."""
    if label not in service.class_names:
        raise HTTPException(400, f"Unknown label '{label}'. Valid: {service.class_names}")
    dest = config.NEW_DIR / label
    dest.mkdir(parents=True, exist_ok=True)

    saved, rejected = 0, []
    for f in files:
        data = await f.read()
        if not is_valid_image(data) or len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
            rejected.append(f.filename)
            continue
        ext = ".png" if (f.filename or "").lower().endswith(".png") else ".jpg"
        (dest / f"{uuid.uuid4().hex}{ext}").write_bytes(data)
        saved += 1

    pending = count_pending()
    auto = False
    if pending >= config.AUTO_RETRAIN_THRESHOLD:
        auto = _start_retrain(trigger=f"auto (>= {config.AUTO_RETRAIN_THRESHOLD} pending images)")
    return {"saved": saved, "rejected": rejected, "pending_images": pending,
            "auto_retrain_threshold": config.AUTO_RETRAIN_THRESHOLD,
            "auto_retrain_started": auto}


def _log(msg):
    retrain_state["log"].append(f"{datetime.now().strftime('%H:%M:%S')}  {msg}")


def _run_retrain():
    try:
        result = retrain(progress=_log)
        service.load()                      # hot-swap the new model
        retrain_state.update(status="done", result=result, error=None)
    except Exception as e:                  # noqa: BLE001
        retrain_state.update(status="failed", error=str(e))
        _log(f"FAILED: {e}")
    finally:
        retrain_state["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _insights.cache_clear()


def _start_retrain(trigger="manual"):
    with _state_lock:
        if retrain_state["status"] == "running":
            return False
        retrain_state.update(status="running", started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             finished_at=None, log=[], result=None, error=None, trigger=trigger)
    threading.Thread(target=_run_retrain, daemon=True).start()
    return True


@app.post("/retrain")
def trigger_retrain():
    if count_pending() == 0:
        raise HTTPException(400, "No new images uploaded yet.")
    if not _start_retrain("manual"):
        raise HTTPException(409, "Retraining is already running.")
    return {"started": True}


@app.get("/retrain/status")
def retrain_status():
    return retrain_state


# ---------------- data insights (for the UI visualizations) ----------------
@app.get("/stats")
def stats():
    out = {}
    for name, d in [("train", config.TRAIN_DIR), ("test", config.TEST_DIR), ("new", config.NEW_DIR)]:
        counts = {c: 0 for c in service.class_names}
        for _, l in list_images(d):
            if l in counts:
                counts[l] += 1
        out[name] = counts
    return out


@lru_cache(maxsize=1)
def _insights():
    import random
    rng = random.Random(config.SEED)
    by_cls = {}
    for p, l in list_images(config.TRAIN_DIR):
        by_cls.setdefault(l, []).append(p)
    result = {}
    for cls, paths in by_cls.items():
        sample = rng.sample(paths, min(60, len(paths)))
        b, g = [], []
        for p in sample:
            img = np.asarray(load_image(p))[::4, ::4]           # subsample pixels for speed
            r_, g_, b_ = img[..., 0].mean(), img[..., 1].mean(), img[..., 2].mean()
            b.append(float((r_ + g_ + b_) / 3))
            g.append(float(g_ / (r_ + g_ + b_ + 1e-9)))
        result[cls] = {"brightness_mean": float(np.mean(b)), "green_ratio_mean": float(np.mean(g)),
                       "n_sampled": len(sample)}
    return result


@app.get("/insights")
def insights():
    return _insights()
