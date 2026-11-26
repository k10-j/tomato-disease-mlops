"""Streamlit UI: predict, data insights, bulk upload + retrain, model status."""
import os
import time

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="Tomato Leaf Disease Classifier", page_icon="🍅", layout="wide")


def pretty(c):
    return c.replace("Tomato___", "").replace("_", " ")


def api(method, path, **kw):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=kw.pop("timeout", 60), **kw)
        return r
    except requests.exceptions.RequestException as e:
        st.error(f"Cannot reach the API at {API_URL}: {e}")
        st.stop()


def fmt_uptime(sec):
    sec = int(sec)
    return f"{sec // 3600}h {(sec % 3600) // 60}m {sec % 60}s"


# ---------- sidebar: live status ----------
health = api("GET", "/health").json()
classes = api("GET", "/classes").json()["classes"]
with st.sidebar:
    st.title("🍅 Tomato Doctor")
    st.metric("API uptime", fmt_uptime(health["uptime_seconds"]))
    st.metric("Model version", f"v{health['model_version']}")
    if health.get("metrics"):
        st.metric("Test accuracy", f"{health['metrics']['accuracy']:.1%}")
    st.metric("Images waiting for retraining", health["pending_images"])
    if st.button("Refresh"):
        st.rerun()

tab_pred, tab_data, tab_retrain, tab_status = st.tabs(
    ["🔍 Predict", "📊 Data insights", "♻️ Upload & retrain", "⚙️ Model status"])

# ---------- Predict ----------
with tab_pred:
    st.header("Diagnose a tomato leaf")
    up = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"], key="pred")
    if up:
        col1, col2 = st.columns(2)
        col1.image(up, caption=up.name, use_container_width=True)
        with st.spinner("Analysing..."):
            r = api("POST", "/predict", files={"file": (up.name, up.getvalue(), up.type)})
        if r.ok:
            res = r.json()
            col2.subheader(pretty(res["class"]))
            col2.progress(res["confidence"], text=f"Confidence: {res['confidence']:.1%}")
            if res["confidence"] < 0.6:
                col2.warning("Low confidence, treat this prediction with caution.")
            top = pd.DataFrame(res["top_k"])
            top["class"] = top["class"].map(pretty)
            col2.bar_chart(top.set_index("class")["confidence"])
        else:
            st.error(r.json().get("detail", r.text))

# ---------- Data insights ----------
with tab_data:
    st.header("What does the data look like?")
    stats = api("GET", "/stats").json()
    ins = api("GET", "/insights", timeout=300).json()

    st.subheader("1. Class distribution")
    df = pd.DataFrame({"train": stats["train"], "test": stats["test"], "new (pending)": stats["new"]})
    df.index = [pretty(c) for c in df.index]
    st.bar_chart(df)
    st.caption("Interpretation: Classes are balanced at about 600 images each (80/20 train/test split), "
               "except Tomato mosaic virus with about 373, because the source dataset has fewer samples of it.")

    di = pd.DataFrame(ins).T
    di.index = [pretty(c) for c in di.index]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("2. Average brightness per class")
        st.bar_chart(di["brightness_mean"])
        st.caption("Interpretation: Average brightness is similar across classes (about 100 to 125), "
                   "so lighting is unlikely to be a shortcut the model relies on. The small differences "
                   "are why brightness augmentation was used in training.")
    with c2:
        st.subheader("3. Leaf greenness per class")
        st.bar_chart(di["green_ratio_mean"])
        st.caption("Interpretation: Most classes have a nearly identical green ratio (about 0.33 to 0.36) because "
                   "the whole photo, including the background, is measured. Colour alone cannot separate the "
                   "diseases, so the model must rely on spot and texture patterns.")

# ---------- Upload & retrain ----------
with tab_retrain:
    st.header("Add new data and retrain")
    st.write("Upload several images of **one** class, then retrain. "
             f"Retraining starts automatically once **{health['auto_retrain_threshold']}+** "
             "images are pending (configurable via `AUTO_RETRAIN_THRESHOLD`).")
    label = st.selectbox("Class of these images", classes, format_func=pretty)
    files = st.file_uploader("Select images", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, key="bulk")
    if st.button("Upload images", disabled=not files):
        with st.spinner("Uploading..."):
            r = api("POST", "/upload", data={"label": label}, timeout=300,
                    files=[("files", (f.name, f.getvalue(), f.type)) for f in files])
        if r.ok:
            j = r.json()
            st.success(f"Saved {j['saved']} images. Pending: {j['pending_images']}.")
            if j["rejected"]:
                st.warning(f"Rejected (not valid images): {j['rejected']}")
            if j["auto_retrain_started"]:
                st.info("Auto-retraining was triggered by the pending-image threshold.")
        else:
            st.error(r.json().get("detail", r.text))

    st.divider()
    pending = api("GET", "/health").json()["pending_images"]
    st.write(f"**Pending images:** {pending}")
    if st.button("Retrain model now", type="primary", disabled=pending == 0):
        r = api("POST", "/retrain")
        if not r.ok:
            st.error(r.json().get("detail", r.text))

    status = api("GET", "/retrain/status").json()
    if status["status"] == "running":
        with st.status("Retraining in progress...", expanded=True) as s:
            while status["status"] == "running":
                st.code("\n".join(status["log"]) or "starting...")
                time.sleep(4)
                status = api("GET", "/retrain/status").json()
        st.rerun()
    elif status["status"] == "done":
        res = status["result"]
        st.success(f"Retraining finished. New model version: v{res['version']}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy before", f"{res['accuracy_before']:.1%}")
        m2.metric("Accuracy after", f"{res['accuracy_after']:.1%}",
                  delta=f"{(res['accuracy_after'] - res['accuracy_before']) * 100:+.1f} pts")
        m3.metric("Training time", f"{res['train_seconds']}s")
        with st.expander("Training log"):
            st.code("\n".join(status["log"]))
    elif status["status"] == "failed":
        st.error(f"Last retraining failed: {status['error']}")

# ---------- Model status ----------
with tab_status:
    st.header("Model status")
    st.json(health)
