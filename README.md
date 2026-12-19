# Diabetes Prediction App

A Streamlit web app that estimates diabetes risk from eight health indicators, using a machine-learning model trained on the PIMA Indians Diabetes dataset.

> **Disclaimer:** This is an educational/screening tool, not a medical diagnosis.

## Features
- Enter patient values manually or load a low-risk / high-risk example
- Shows predicted class and risk probability
- Adjustable decision threshold (default 0.26, tuned for higher sensitivity)
- Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing and filled with the median, matching how the model was trained

## Model
- Pipeline: median imputer, standard scaler, SelectKBest (6 features), SVM (RBF kernel)
- Test-set results at the tuned threshold: sensitivity about 0.87, specificity about 0.65
- Full workflow (cleaning, EDA, model comparison, threshold tuning) is in `db.ipynb`

## Project Structure
```
├── app.py                  # Streamlit app
├── db.ipynb                # Training notebook
├── diabetes.csv            # PIMA dataset
├── final_model.pkl         # Trained pipeline
├── feature_cols.pkl        # Feature order
├── feature_medians.pkl     # Default input values
└── requirements.txt
```

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

To retrain the model, run all cells in `db.ipynb`; it regenerates the three `.pkl` files.

## Notes
- If you see a scikit-learn version error when loading the model, install the same version used for training, or retrain with the notebook.
- Only load `.pkl` files from sources you trust.

## Dataset
PIMA Indians Diabetes Database (National Institute of Diabetes and Digestive and Kidney Diseases).
