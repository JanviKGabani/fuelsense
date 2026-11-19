"""FuelSense: estimate a meal's nutrition and your post-meal glucose peak from a photo.

Pipeline: CLIP image embedding -> RidgeCV per nutrient -> HistGradientBoosting for the
glucose peak, with quantile models for the likely range. Research prototype only.
"""
import joblib, numpy as np, pandas as pd, torch, gradio as gr
from pathlib import Path
from PIL import ImageOps
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).parent
CLIP_NAME = "openai/clip-vit-base-patch16"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

bundle = joblib.load(ROOT / "fuelsense_models.joblib")
clip = CLIPModel.from_pretrained(CLIP_NAME).to(DEVICE).eval()
proc = CLIPProcessor.from_pretrained(CLIP_NAME)

ACTIVITY_METS = {
    "Mostly sitting": 1.2,
    "Light movement (slow walk, chores)": 2.2,
    "Active (brisk walk)": 3.5,
}


def a1c_group(a1c):
    if a1c < 5.7:
        return "Healthy"
    if a1c < 6.5:
        return "Prediabetes"
    return "Type 2 diabetes"


def fuelsense(img, a1c, fasting, age, bmi, meal_type, activity, b=bundle):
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


def predict(img, a1c, fasting, age, bmi, meal_type, activity):
    if img is None:
        return "Please upload a photo of your meal."
    nut, group, level, low, high = fuelsense(img, a1c, fasting, age, bmi, meal_type, activity)
    return f"""
### Estimated nutrition
**{nut['Calories']:.0f} kcal** · {nut['Carbs']:.0f}g carbs · {nut['Protein']:.0f}g protein · {nut['Fat']:.0f}g fat

### Estimated sugar level after this meal
Peak in the next 2 hours: **about {level:.0f} mg/dL**
Likely range: **{low:.0f} to {high:.0f} mg/dL**

Profile group from your A1c: {group}
"""


DISCLAIMER = (
    "**FuelSense is a research prototype, not a medical device.** It was built on the CGMacros "
    "dataset (45 adults, ~1,700 meals). Estimates are off by about 30 mg/dL on average, and more "
    "for people with diabetes. Do not use it to make any treatment, insulin or dietary decision. "
    "Talk to a clinician about your blood sugar."
)

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Photo of your meal"),
        gr.Number(value=5.5, label="A1c (%) from your latest blood test"),
        gr.Number(value=95, label="Fasting glucose (mg/dL) from your latest blood test"),
        gr.Number(value=40, label="Age"),
        gr.Number(value=25, label="BMI"),
        gr.Dropdown(["breakfast", "lunch", "dinner", "snack"], value="lunch", label="Meal"),
        gr.Radio(list(ACTIVITY_METS), value="Mostly sitting",
                 label="In the hour after eating, you will mostly be..."),
    ],
    outputs=gr.Markdown(),
    title="FuelSense",
    description=("Upload a meal photo to estimate its nutrition and your blood sugar level after "
                 "eating, with no glucose sensor. Research prototype — see the note below."),
    article=DISCLAIMER,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
