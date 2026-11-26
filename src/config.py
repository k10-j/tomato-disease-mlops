"""Central configuration. Paths can be overridden with environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
NEW_DIR = DATA_DIR / "new"          # freshly uploaded images waiting for retraining

MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))
MODEL_PATH = MODELS_DIR / "tomato_model.h5"
CLASSES_PATH = MODELS_DIR / "class_names.json"
METADATA_PATH = MODELS_DIR / "metadata.json"
ARCHIVE_DIR = MODELS_DIR / "archive"  # previous model versions

IMG_SIZE = (224, 224)
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_MB = 10

# Retraining
AUTO_RETRAIN_THRESHOLD = int(os.getenv("AUTO_RETRAIN_THRESHOLD", "50"))  # pending images that trigger retraining
REPLAY_PER_CLASS = int(os.getenv("REPLAY_PER_CLASS", "100"))             # old images mixed in to avoid forgetting
RETRAIN_EPOCHS = int(os.getenv("RETRAIN_EPOCHS", "5"))
RETRAIN_LR = float(os.getenv("RETRAIN_LR", "1e-4"))
SEED = 42
