# 🍅 Tomato Leaf Disease Classification: MLOps Pipeline

End-to-end ML pipeline that classifies tomato leaf photos into 10 classes
(9 diseases + healthy) using MobileNetV2 transfer learning, served through a
FastAPI backend and a Streamlit UI, containerised with Docker, load-tested with
Locust and deployed to the cloud.

| | |
|---|---|
| **Video demo (YouTube)** | `<PASTE LINK>` |
| **Live UI** | `<PASTE URL>` |
| **Live API docs** | `<PASTE URL>/docs` |

## Problem and data
- **Task:** image classification, so a farmer can photograph a tomato leaf and get a diagnosis.
- **Data:** PlantVillage (color images), tomato classes only, capped at 600 images/class, 80/20 train/test split (see notebook).
- **Model:** MobileNetV2 (ImageNet weights), new head (GAP, Dropout 0.3, Dense softmax), two-stage training (head, then fine-tune top 30 layers).
- **Test results:** accuracy 84.7%, weighted precision 0.853, recall 0.847, F1 0.843 (see `notebook/`).

## Repository layout
```
tomato-disease-mlops/
├── README.md
├── notebook/tomato_disease_classifier.ipynb   # EDA, training, evaluation
├── src/
│   ├── preprocessing.py   # image loading, tf.data pipelines
│   ├── model.py           # load / evaluate / retrain
│   └── prediction.py      # in-memory prediction service
├── app.py                 # FastAPI backend
├── ui.py                  # Streamlit UI
├── locustfile.py          # load test
├── data/train, data/test  # dataset (data/new = uploads awaiting retraining)
├── models/                # tomato_model.h5, class_names.json, metadata.json
├── Dockerfile.api, Dockerfile.ui, docker-compose.yml, nginx.conf
└── requirements*.txt
```

## Setup

### 1. Get the data and model
Copy `data/` and `models/` (from the Colab backup `tomato-disease-mlops.zip`) into the repo root.
`models/` must contain `tomato_model.h5` and `class_names.json`.

### 2a. Run with Docker (recommended)
```bash
docker compose up --build
# UI  -> http://localhost:8501
# API -> http://localhost:8000/docs
```
Scale the API behind the nginx load balancer:
```bash
docker compose up -d --scale api=3
```

### 2b. Run locally (no Docker)
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --port 8000            # terminal 1
API_URL=http://localhost:8000 streamlit run ui.py   # terminal 2
```

## API
| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/predict` | single image, returns class, confidence and top-3 |
| POST | `/upload` | bulk upload of images for ONE class (`label` form field) |
| POST | `/retrain` | start retraining in the background |
| GET | `/retrain/status` | live log, state, before/after accuracy |
| GET | `/health` | uptime, model version, metrics, pending images |
| GET | `/stats`, `/insights` | data used by the UI visualizations |

## Retraining
1. Upload images in the UI (pick the class, select many files).
2. Retraining starts **automatically** when pending images reach `AUTO_RETRAIN_THRESHOLD` (default 50), or on **button click**.
3. The current model is fine-tuned on the new images plus a replay sample of old data (`REPLAY_PER_CLASS`, default 100/class) to avoid forgetting.
4. Old model is archived (`models/archive/`), the new one hot-swaps into the API, and metrics before/after are shown in the UI.

## Load testing (Locust)
```bash
pip install locust
locust -f locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 60s --csv results/run_1
```
Run the same test with 1, 2 and 3 API containers (`docker compose up -d --scale api=N`).

| Containers | Users | Req/s | Median (ms) | 95th pct (ms) | Failures |
|---|---|---|---|---|---|
| 1 | 50 | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| 2 | 50 | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| 3 | 50 | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

_Add screenshots from `results/` and a 2-3 sentence conclusion on how latency and throughput changed._

## Deployment (Render)
`render.yaml` defines two Docker web services: `tomato-api` (2 GB plan, TensorFlow) and `tomato-ui` (free plan).
1. Push this repo (including `data/` and `models/`) to GitHub.
2. Render dashboard: **New + > Blueprint**, select the repo, apply.
3. When both services are live, open `tomato-ui` > **Environment** and set
   `API_URL=https://<tomato-api-name>.onrender.com`, then redeploy the UI.
4. Check `https://<tomato-api-name>.onrender.com/health` and open the UI URL.

Notes: Render's disk is ephemeral, so retrained models and uploaded images reset when the API redeploys or restarts.
The free UI sleeps after inactivity and takes about a minute to wake up.

## Limitations
- PlantVillage photos are lab-style on plain backgrounds, so field photos may perform worse.
- Several photos of the same physical leaf may be split across train/test, so test accuracy may be optimistic.
- Retraining only supports the 10 existing classes.
