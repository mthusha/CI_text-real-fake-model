import joblib
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from features.feature_extraction import extract_pairwise_features

MODEL_PATH = "model/fake_real_ann_model.pkl"

def load_model():
    return joblib.load(MODEL_PATH)

def predict_real_text(text1, text2):
    model = load_model()
    features = extract_pairwise_features(text1, text2)

    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0]

    return prediction, proba
