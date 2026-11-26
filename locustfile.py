"""Flood simulation. Example:
    locust -f locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 60s --csv results/run_1c
"""
import glob
import random

from locust import HttpUser, between, task

IMAGES = sorted(glob.glob("data/test/**/*.jpg", recursive=True))
random.Random(0).shuffle(IMAGES)
PAYLOADS = [open(p, "rb").read() for p in IMAGES[:30]]
assert PAYLOADS, "No images found under data/test - put your dataset there first."


class TomatoUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task(10)
    def predict(self):
        img = random.choice(PAYLOADS)
        self.client.post("/predict", files={"file": ("leaf.jpg", img, "image/jpeg")}, name="/predict")

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")
