import streamlit as st
import numpy as np
import pickle

# ✅ Step 2: Load your trained model
with open("knn_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Streamlit UI
st.title("❤️ Heart Disease Prediction App")
st.write("Enter patient details below:")

# Input fields (example features, make sure they match your dataset order)
age = st.number_input("Age", min_value=1, max_value=120, value=40)
sex = st.selectbox("Sex (1=Male, 0=Female)", [0, 1])
cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
chol = st.number_input("Cholesterol", min_value=100, max_value=600, value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
exang = st.selectbox("Exercise Induced Angina (1=Yes, 0=No)", [0, 1])
oldpeak = st.number_input("Oldpeak (ST depression)", min_value=0.0, max_value=10.0, value=1.0, format="%.1f")
slope = st.selectbox("Slope (0-2)", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
thal = st.selectbox("Thal (0=Normal, 1=Fixed Defect, 2=Reversible Defect)", [0, 1, 2])

if st.button("Predict"):
    new_patient = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                             thalach, exang, oldpeak, slope, ca, thal]])
    
    new_patient[:, [0, 3, 4, 7, 9]] = scaler.transform(new_patient[:, [0, 3, 4, 7, 9]])
    prediction = model.predict(new_patient)
    if prediction[0] == 1:
        st.error("⚠️ Patient likely has Heart Disease")
    else:
        st.success("✅ Patient does not have Heart Disease")
