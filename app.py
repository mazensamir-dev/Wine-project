import streamlit as st
import numpy as np
import joblib

from keras.models import load_model

# Load saved files
model = load_model("wine_model.keras")
scaler = joblib.load("scaler.pkl")

st.title("🍷 Wine Classification")

feature_names = [
    "Alcohol",
    "Malic Acid",
    "Ash",
    "Alcalinity of Ash",
    "Magnesium",
    "Total Phenols",
    "Flavanoids",
    "Nonflavanoid Phenols",
    "Proanthocyanins",
    "Color Intensity",
    "Hue",
    "OD280/OD315",
    "Proline"
]

features = []

col1, col2 = st.columns(2)

for i, feature in enumerate(feature_names):

    if i % 2 == 0:
        value = col1.number_input(feature, value=0.0)
    else:
        value = col2.number_input(feature, value=0.0)

    features.append(value)

if st.button("Predict"):

    x = np.array(features).reshape(1, -1)

    x = scaler.transform(x)

    prediction = model.predict(x, verbose=0)

    predicted_class = np.argmax(prediction)

    st.success(f"Predicted Wine Class: {predicted_class}")

    st.write("Prediction Probabilities")

    st.write({
        "Class 0": float(prediction[0][0]),
        "Class 1": float(prediction[0][1]),
        "Class 2": float(prediction[0][2]),
    })