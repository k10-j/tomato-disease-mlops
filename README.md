# 🍅 Tomato Leaf Disease Classification: MLOps Pipeline

End-to-end ML pipeline that classifies tomato leaf photos into 10 classes
(9 diseases + healthy) using a custom CNN trained from scratch, served through a
FastAPI backend and a Streamlit UI, containerised with Docker, load-tested with
Locust and deployed to the cloud.

| | |
|---|---|
| **Video demo (YouTube)** | https://youtu.be/QiOVuANbzZA |
| **Live UI** | https://tomato-ui.onrender.com |
| **Live API docs** | https://tomato-api-at87.onrender.com/docs |

## Problem and data
- **Task:** image classification, so a farmer can photograph a tomato leaf and get a diagnosis.
- **Data:** PlantVillage (color images), tomato classes only, capped at 600 images/class, 80/20 train/test split (see notebook).
- **Model:** Custom CNN built and trained from scratch (no pretrained weights): 4 conv blocks (2× Conv3x3 + BatchNorm + ReLU, MaxPool, Dropout) with 32/64/128/256 filters, global average pooling, Dense(256), Dropout 0.4, softmax. Resizing to 128×128 and scaling happen inside the model. L2 regularisation, augmentation, and early stopping were used.
- **Test results:** accuracy 84.5%, weighted precision 0.864, recall 0.845, F1 0.847 (see `notebook/`).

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

**Setup:** Locust sends `POST /predict` (weight 10) and `GET /health` (weight 1) with 50 simulated users (spawn rate 10/s) for 60 seconds. Requests go through an nginx load balancer that round-robins across N API containers (`docker compose up -d --scale api=N`). Everything ran on one Windows laptop with Docker Desktop, so all containers share the same CPU and memory.

| Containers | Requests | Req/s | Median (ms) | 95th pct (ms) | Max (ms) | Failures |
|---|---|---|---|---|---|---|
| 1 | 449 | 7.6 | 5,500 | 7,300 | 8,166 | 0 |
| 2 | 871 | 14.8 | 2,500 | 4,400 | 5,214 | 0 |
| 3 | 978 | 16.4 | 1,900 | 5,100 | 6,078 | 0 |

**Conclusion:** Going from 1 to 2 containers almost doubled throughput (7.6 to 14.8 req/s) and cut median latency by 55% (5.5 s to 2.5 s) and the 95th percentile by 40%. A third container added only about 11% throughput, and the 95th percentile rose slightly (4.4 s to 5.1 s). This diminishing return is expected because all containers, nginx and the UI compete for the same CPU cores on one machine; on separate machines scaling would likely be closer to linear. No request failed in any run, so the service stays stable under 50 concurrent users, but predictions run on CPU, so latency is high at this load. The 1-container run was recorded earlier in the day than the other two, so machine load may have differed slightly.

![1 container](results/run_1c.png)
![2 containers](results/run_2c.png)
![3 containers](results/run_3c.png)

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
