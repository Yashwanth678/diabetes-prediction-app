from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Prediction", layout="centered")

BASE_DIR = Path(__file__).parent
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
INT_COLS = ["Pregnancies", "Age"]
DEFAULT_THRESHOLD = 0.26  # tuned in the notebook for ~87% sensitivity

FALLBACK_DEFAULTS = {
    "Pregnancies": 3, "Glucose": 117, "BloodPressure": 72, "SkinThickness": 29,
    "Insulin": 125, "BMI": 32.3, "DiabetesPedigreeFunction": 0.37, "Age": 29,
}

PRESETS = {
    "Custom (manual)": {},
    "Low-risk example": {
        "Pregnancies": 0, "Glucose": 85, "BloodPressure": 70, "SkinThickness": 20,
        "Insulin": 85, "BMI": 22.0, "DiabetesPedigreeFunction": 0.2, "Age": 22,
    },
    "High-risk example": {
        "Pregnancies": 8, "Glucose": 190, "BloodPressure": 90, "SkinThickness": 35,
        "Insulin": 200, "BMI": 40.0, "DiabetesPedigreeFunction": 0.9, "Age": 55,
    },
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "final_model.pkl")
    cols = joblib.load(BASE_DIR / "feature_cols.pkl")
    med_file = BASE_DIR / "feature_medians.pkl"
    medians = joblib.load(med_file) if med_file.exists() else {}
    return model, cols, medians


st.title("Diabetes Prediction")
st.caption("Predicts diabetes risk from PIMA health indicators.")

required = ["final_model.pkl", "feature_cols.pkl"]
if not all((BASE_DIR / f).exists() for f in required):
    st.error(f"Missing model files. Keep {', '.join(required)} in the same folder as app.py.")
    st.stop()

model, feature_cols, medians = load_artifacts()

if not hasattr(model, "predict_proba"):
    st.error("Saved model has no predict_proba().")
    st.stop()


def default_for(col):
    return float(medians.get(col, FALLBACK_DEFAULTS.get(col, 0.0)))


st.subheader("Inputs")
preset_name = st.selectbox("Quick test case", list(PRESETS))
preset = PRESETS[preset_name]

with st.form("form"):
    left, right = st.columns(2)
    inputs = {}

    for i, col in enumerate(feature_cols):
        value = preset.get(col, default_for(col))
        key = f"{preset_name}_{col}"
        with (left if i % 2 == 0 else right):
            if col in INT_COLS:
                inputs[col] = st.number_input(col, value=int(round(value)), min_value=0, step=1, key=key)
            elif col in ZERO_AS_MISSING:
                inputs[col] = st.number_input(
                    col, value=float(value), min_value=0.0, key=key,
                    help="Enter 0 if unknown; it will be replaced by the dataset median.",
                )
            else:
                inputs[col] = st.number_input(col, value=float(value), min_value=0.0, key=key)

    with st.expander("Advanced (optional)"):
        threshold = st.slider("Decision threshold", 0.10, 0.90, DEFAULT_THRESHOLD, 0.01,
                              help="Lower = catches more cases (higher sensitivity) but more false alarms.")

    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([inputs], columns=feature_cols)
    present = [c for c in ZERO_AS_MISSING if c in row.columns]
    row[present] = row[present].replace(0, np.nan)  # the model's imputer fills these

    proba = float(model.predict_proba(row)[0, 1])
    likely = proba >= threshold

    st.subheader("Result")
    (st.warning if likely else st.success)(f"Diabetes: {'Likely' if likely else 'Unlikely'}")
    st.write(f"**Risk probability:** {proba:.3f}  (threshold {threshold:.2f})")
    st.progress(min(max(proba, 0.0), 1.0))
    st.caption("Educational/screening output only, not a medical diagnosis.")
