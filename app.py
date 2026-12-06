"""Streamlit interface for the trained flower classifier."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

IMG_SIZE = 160
BASE_DIR = Path(__file__).resolve().parent
st.set_page_config(page_title="Plant Species Detector", page_icon="🌼")


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(BASE_DIR / "best_plant_species_model.keras")
    with (BASE_DIR / "species_labels.json").open(encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels


st.title("Plant Species Classifier")
st.caption("Trained on tf_flowers: daisy, dandelion, roses, sunflowers and tulips.")
try:
    model, labels = load_assets()
except (OSError, ValueError) as exc:
    st.error("Model or labels are unavailable. Run the training script first.")
    st.stop()

uploaded = st.file_uploader("Upload a flower image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("Could not read this image. Please upload a valid JPG or PNG.")
        st.stop()
    st.image(image, caption="Uploaded image", use_container_width=True)
    resized = image.resize((IMG_SIZE, IMG_SIZE))
    arr = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
    probs = model.predict(arr, verbose=0)[0]
    top3_idx = np.argsort(probs)[::-1][:3]
    best_idx = int(top3_idx[0])
    best_conf = float(probs[best_idx])
    st.subheader(f"Top prediction: {labels[best_idx].title()} ({best_conf:.1%})")
    if best_conf < 0.60:
        st.warning("Low confidence: the image may be blurry, off-angle, or outside the five trained species.")
    st.write("### Top 3 species probabilities")
    chart_data = pd.DataFrame({"Species": [labels[int(i)].title() for i in top3_idx],
                               "Probability": [float(probs[int(i)]) for i in top3_idx]})
    st.bar_chart(chart_data, x="Species", y="Probability", sort=False)
    st.caption("A high score does not guarantee the image belongs to one of the five species.")
