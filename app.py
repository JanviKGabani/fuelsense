"""FuelSense: estimate a meal's nutrition and your post-meal glucose peak from a photo.

Pipeline: CLIP image embedding -> RidgeCV per nutrient -> HistGradientBoosting for the
2-hour glucose peak, with quantile models giving a likely range.

Research prototype built on the CGMacros dataset. Not a medical device.
"""
from pathlib import Path

import joblib, numpy as np, pandas as pd, streamlit as st, torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).parent
CLIP_NAME = "openai/clip-vit-base-patch16"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ACTIVITY_METS = {
    "Mostly sitting": 1.2,
    "Light movement (slow walk, chores)": 2.2,
    "Active (brisk walk)": 3.5,
}

st.set_page_config(page_title="FuelSense", page_icon="🍽️", layout="wide")


@st.cache_resource(show_spinner="Loading the trained models…")
def load_bundle():
    return joblib.load(ROOT / "fuelsense_models.joblib")


@st.cache_resource(show_spinner="Loading CLIP (first run downloads ~600 MB)…")
def load_clip():
    clip = CLIPModel.from_pretrained(CLIP_NAME).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_NAME)
    return clip, proc


def a1c_group(a1c):
    if a1c < 5.7:
        return "Healthy"
    if a1c < 6.5:
        return "Prediabetes"
    return "Type 2 diabetes"


def fuelsense(img, a1c, fasting, age, bmi, meal_type, activity):
    b = load_bundle()
    clip, proc = load_clip()

    img = ImageOps.exif_transpose(img).convert("RGB")
    pixels = proc(images=[img], return_tensors="pt")["pixel_values"].to(DEVICE)
    with torch.no_grad():
        f = clip.visual_projection(clip.vision_model(pixel_values=pixels).pooler_output)
    f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()

    nut = {t: max(0.0, float(m.predict(f)[0])) for t, m in b["nutrient_models"].items()}

    group = a1c_group(a1c)
    row = {
        f"group_{group}": 1, f"meal_type_{meal_type}": 1,
        "Age": age, "BMI": bmi, "A1c PDL (Lab)": a1c, "Fasting GLU - PDL (Lab)": fasting,
        "pred_cal": nut["Calories"], "pred_carbs": nut["Carbs"],
        "pred_protein": nut["Protein"], "pred_fat": nut["Fat"],
        "post_mets": ACTIVITY_METS[activity],
    }
    X = pd.DataFrame([row]).reindex(columns=b["feature_cols"], fill_value=0)

    level = float(b["glucose_mid"].predict(X)[0])
    low = float(b["glucose_low"].predict(X)[0]) - b["margins"][group]
    high = float(b["glucose_high"].predict(X)[0]) + b["margins"][group]
    return nut, group, level, min(low, level), max(high, level)


# ---------------- UI ----------------
st.title("🍽️ FuelSense")
st.caption("Estimate a meal's nutrition and your blood sugar afterwards from a photo, "
           "with no glucose sensor.")

st.error(
    "**Not a medical device.** This is a research prototype built on the CGMacros dataset "
    "(45 adults, ~1,700 meals). Estimates are off by about **30 mg/dL on average**, and more "
    "for people with diabetes. Do not use it for any treatment, insulin or dietary decision.",
    icon="⚠️",
)

with st.sidebar:
    st.header("Your details")
    st.caption("From your latest blood test, if you have one. The defaults are "
               "typical healthy values.")
    a1c = st.number_input("A1c (%)", min_value=3.0, max_value=15.0, value=5.5, step=0.1)
    fasting = st.number_input("Fasting glucose (mg/dL)", min_value=50, max_value=400, value=95)
    age = st.number_input("Age", min_value=1, max_value=120, value=40)
    bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=25.0, step=0.5)
    meal_type = st.selectbox("Meal", ["breakfast", "lunch", "dinner", "snack"], index=1)
    activity = st.radio("In the hour after eating, you will mostly be…",
                        list(ACTIVITY_METS), index=0)
    st.divider()
    st.markdown(
        "**How it works**\n\n"
        "1. CLIP turns the meal photo into a 512-number embedding.\n"
        "2. A RidgeCV model per nutrient predicts calories, carbs, protein and fat.\n"
        "3. HistGradientBoosting predicts the 2-hour glucose peak from that nutrition plus "
        "your profile and planned activity.\n"
        "4. Quantile models give the likely range, widened per A1c group by the model's own "
        "observed error."
    )
    st.markdown("[Source code](https://github.com/JanviKGabani/fuelsense) · "
                "[Portfolio](https://janvikgabani.github.io)")

tab_up, tab_cam = st.tabs(["📁 Upload a meal photo", "📷 Use your camera"])
with tab_up:
    upload = st.file_uploader("Photo of your meal", type=["jpg", "jpeg", "png", "webp"])
with tab_cam:
    shot = st.camera_input("Take a photo of your meal")

source = upload or shot
if source is None:
    st.info("Upload or take a photo of a meal to get an estimate.")
    st.stop()

img = Image.open(source)
with st.spinner("Analysing the meal…"):
    nut, group, level, low, high = fuelsense(img, a1c, fasting, age, bmi, meal_type, activity)

left, right = st.columns([1, 1.3])
with left:
    st.image(img, caption="Your meal", use_container_width=True)
with right:
    st.subheader("Estimated nutrition")
    c = st.columns(4)
    c[0].metric("Calories", f"{nut['Calories']:.0f}", "kcal", delta_color="off")
    c[1].metric("Carbs", f"{nut['Carbs']:.0f} g")
    c[2].metric("Protein", f"{nut['Protein']:.0f} g")
    c[3].metric("Fat", f"{nut['Fat']:.0f} g")

    st.subheader("Estimated sugar level after this meal")
    st.metric("Peak in the next 2 hours", f"{level:.0f} mg/dL",
              f"likely {low:.0f}–{high:.0f}", delta_color="off")
    st.caption(f"Profile group from your A1c: **{group}**")
    st.progress(min(max((level - 70) / 130, 0.0), 1.0))
    st.caption("The bar spans roughly 70–200 mg/dL for context only.")
