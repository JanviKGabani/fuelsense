# FuelSense

Estimate a meal's nutrition and your blood sugar peak afterwards from a photo, with no glucose sensor.

**Live demo:** coming soon · **Portfolio:** [janvikgabani.github.io](https://janvikgabani.github.io)

## Not a medical device

A research prototype built on the [CGMacros](https://physionet.org/content/cgmacros/) dataset (45 adults, ~1,700 meals). Estimates are off by about 30 mg/dL on average, and more for people with diabetes. Do not use it for any treatment, insulin or dietary decision.

## How it works

1. **Photo → features.** CLIP (`openai/clip-vit-base-patch16`) turns the meal photo into a 512-value embedding.
2. **Features → nutrition.** A RidgeCV model per nutrient predicts calories, carbs, protein and fat.
3. **Nutrition + profile → glucose.** HistGradientBoosting predicts the 2-hour glucose peak from the predicted nutrition plus age, BMI, A1c, fasting glucose, meal type and planned activity.
4. **Range.** Quantile models (10th/90th percentile) give a likely range, widened per A1c group by the model's own observed error.

Results: 17% lower calorie error and 26% lower glucose error than the baseline.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py          # Streamlit version
python gradio_app.py          # original Gradio version
```

The first run downloads the CLIP weights (~600 MB) from Hugging Face and caches them.

## Files

| Path | What it is |
|---|---|
| `app.py` | Streamlit demo |
| `gradio_app.py` | Original Gradio demo |
| `fuelsense_models.joblib` | Trained nutrient and glucose models, range margins, feature order |

Requires **Python 3.12**: the saved models need `scikit-learn==1.6.1`, which has no wheels for 3.13+.
