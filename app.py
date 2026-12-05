"""
Streamlit dashboard — Aerial Object Classification & Detection (Bird vs Drone).

Run from the project root:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import config
from src.inference import Classifier, Detector, classifier_paths, open_image

st.set_page_config(page_title="Bird vs Drone — Aerial AI", page_icon="🛰️",
                   layout="wide")

LABEL_STYLE = {
    "bird": ("🐦 Bird", "#2a9d8f"),
    "drone": ("🚁 Drone", "#e76f51"),
    "uncertain": ("❔ Uncertain", "#8d99ae"),
}
YOLO_WEIGHTS = config.YOLO_MODELS_DIR / "best.pt"


# --------------------------------------------------------------------------
# Cached model loaders (each model is loaded once per server process)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading classifier…")
def get_classifier(path: str) -> Classifier:
    return Classifier(path)


@st.cache_resource(show_spinner="Loading YOLOv8…")
def get_detector(path: str) -> Detector:
    return Detector(path)


def read_csv(path: Path):
    try:
        return pd.read_csv(path) if path.exists() else None
    except Exception:  # noqa: BLE001 — a bad report must never break the app
        return None


def badge(label_key: str, confidence: float) -> str:
    text, color = LABEL_STYLE[label_key]
    return (f"<div style='background:{color};color:white;padding:18px 22px;"
            f"border-radius:12px;font-size:30px;font-weight:700;"
            f"text-align:center'>{text}"
            f"<div style='font-size:17px;font-weight:500;margin-top:4px'>"
            f"confidence {confidence:.1%}</div></div>")


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("🛰️ Aerial AI")
mode = st.sidebar.radio("Mode", ["Classification", "Object Detection (YOLOv8)"])

available = classifier_paths()
model_choice = None
if mode == "Classification":
    if available:
        model_choice = st.sidebar.selectbox("Classifier", list(available))
    threshold = st.sidebar.slider(
        "Confidence threshold", 0.50, 0.99, 0.60, 0.01,
        help="Predictions below this confidence are shown as 'Uncertain'.")
else:
    threshold = st.sidebar.slider(
        "Confidence threshold", 0.05, 0.95, 0.25, 0.05,
        help="Boxes below this confidence are hidden.")
    iou = st.sidebar.slider("NMS IoU threshold", 0.10, 0.90, 0.45, 0.05,
                            help="Higher keeps more overlapping boxes.")

st.sidebar.markdown("---")
st.sidebar.caption("Model status")
st.sidebar.write(("✅" if available else "❌") + f" Classifiers: {len(available)}")
st.sidebar.write(("✅" if YOLO_WEIGHTS.exists() else "❌") + " YOLOv8 best.pt")

# --------------------------------------------------------------------------
# Main panel
# --------------------------------------------------------------------------
st.title("Aerial Object Classification & Detection")
st.markdown("Distinguish **birds** from **drones** in aerial imagery — for "
            "airspace security, airport bird-strike prevention and wildlife "
            "protection.")

left, right = st.columns([3, 2])
with left:
    upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
with right:
    samples = sorted(config.SAMPLE_IMAGES_DIR.glob("*.jpg")) \
        if config.SAMPLE_IMAGES_DIR.exists() else []
    sample = st.selectbox("…or try a sample image",
                          ["—"] + [p.name for p in samples])

source = None
if upload is not None:
    source = upload.getvalue()
elif sample != "—":
    source = config.SAMPLE_IMAGES_DIR / sample

if source is None:
    st.info("Upload a .jpg, .jpeg or .png image (or pick a sample) to begin.")
    st.stop()

try:
    image = open_image(source)
except ValueError as exc:
    st.error(f"⚠️ {exc}. Please upload a valid image file.")
    st.stop()

col_img, col_out = st.columns(2)

# ---------------------------- Classification ------------------------------
if mode == "Classification":
    with col_img:
        st.image(image, caption=f"Input image ({image.width}×{image.height})",
                 width="stretch")
    with col_out:
        if not available:
            st.warning("No trained classifier found in `models/classification/`. "
                       "Run `python -m src.train_classifier` and "
                       "`python -m src.evaluate` first.")
            st.stop()
        try:
            clf = get_classifier(str(available[model_choice]))
            with st.spinner("Classifying…"):
                res = clf.predict(image)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")
            st.stop()

        key = res.label if res.confidence >= threshold else "uncertain"
        st.markdown(badge(key, res.confidence), unsafe_allow_html=True)
        if key == "uncertain":
            st.caption(f"Model leans **{res.label}** but is below the "
                       f"{threshold:.0%} threshold.")
        st.write("")
        st.write("**Class probabilities**")
        st.progress(res.prob_bird, text=f"Bird — {res.prob_bird:.1%}")
        st.progress(res.prob_drone, text=f"Drone — {res.prob_drone:.1%}")
        st.caption(f"Model: {model_choice}")

        meta_path = config.CLS_MODELS_DIR / "best_model.json"
        if model_choice.startswith("Best") and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            st.caption(f"Auto-selected: `{meta['source_model']}` · test accuracy "
                       f"{meta['test_accuracy']:.1%} · test F1 {meta['test_f1']:.3f}")

# ------------------------------ Detection ---------------------------------
else:
    if not YOLO_WEIGHTS.exists():
        with col_img:
            st.image(image, width="stretch")
        with col_out:
            st.warning("`models/yolov8/best.pt` not found. Train it with "
                       "`python -m src.yolo_detection --step all`.")
        st.stop()
    try:
        det = get_detector(str(YOLO_WEIGHTS))
        with st.spinner("Detecting…"):
            annotated, dets = det.predict(image, conf=threshold, iou=iou)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Detection failed: {exc}")
        st.stop()

    with col_img:
        st.image(image, caption="Input image", width="stretch")
    with col_out:
        st.image(annotated, caption=f"Detections (conf ≥ {threshold:.2f})",
                 width="stretch")

    n_bird = sum(d.label == "bird" for d in dets)
    n_drone = sum(d.label == "drone" for d in dets)
    m1, m2, m3 = st.columns(3)
    m1.metric("Objects", len(dets))
    m2.metric("🐦 Birds", n_bird)
    m3.metric("🚁 Drones", n_drone)
    if n_drone:
        st.error(f"🚨 {n_drone} drone(s) detected in the scene.")
    if dets:
        st.dataframe(pd.DataFrame([{
            "class": d.label,
            "confidence": f"{d.confidence:.1%}",
            "x1": round(d.box_xyxy[0]), "y1": round(d.box_xyxy[1]),
            "x2": round(d.box_xyxy[2]), "y2": round(d.box_xyxy[3]),
        } for d in dets]), width="stretch", hide_index=True)
    else:
        st.info("No objects above the confidence threshold — try lowering it.")

# ------------------------------ Model report ------------------------------
with st.expander("📊 Model performance"):
    cmp_df = read_csv(config.METRICS_DIR / "model_comparison.csv")
    yolo_df = read_csv(config.METRICS_DIR / "yolo_metrics.csv")
    if cmp_df is not None:
        st.write("**Classification — model comparison**")
        cols = [c for c in ["model", "test_accuracy", "test_precision",
                            "test_recall", "test_f1", "training_time_min",
                            "val_test_gap", "selected"] if c in cmp_df]
        st.dataframe(cmp_df[cols], hide_index=True, width="stretch")
    if yolo_df is not None:
        st.write("**Detection — YOLOv8**")
        st.dataframe(yolo_df, hide_index=True, width="stretch")
    if cmp_df is None and yolo_df is None:
        st.write("Reports appear here after running the evaluation scripts.")
