import streamlit as st
import pandas as pd
import joblib

# ===============================
# CONFIG
# ===============================
st.set_page_config(
    page_title="Prediksi Obesitas",
    page_icon="🤖",
    layout="wide"
)

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_all():
    rf = joblib.load("model_output/random_forest_model.pkl")
    xgb = joblib.load("model_output/xgboost_model.pkl")
    encoders = joblib.load("model_output/all_encoders.pkl")
    return rf, xgb, encoders

rf_model, xgb_model, encoders = load_all()

# ===============================
# HEADER
# ===============================
st.title("🤖 Prediksi Tingkat Obesitas")
st.caption("Machine Learning - Random Forest & XGBoost")

# ===============================
# PILIH MODEL
# ===============================
model_choice = st.sidebar.selectbox(
    "Pilih Model",
    ["Random Forest", "XGBoost"]
)

# ===============================
# INPUT USER
# ===============================
st.subheader("📋 Masukkan Data")

col1, col2, col3 = st.columns(3)

with col1:
    Gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])
    Age = st.number_input("Umur", 1, 100, 25)
    Height = st.number_input("Tinggi (cm)", 120, 220, 165)

with col2:
    Weight = st.number_input("Berat (kg)", 30, 200, 60)
    family_history = st.selectbox("Riwayat Obesitas", ["yes", "no"])
    FAVC = st.selectbox("Sering konsumsi kalori tinggi?", ["yes", "no"])

with col3:
    FCVC = st.slider("Konsumsi sayur", 1, 3, 2)
    NCP = st.slider("Jumlah makan", 1, 4, 3)
    CH2O = st.slider("Konsumsi air", 1, 3, 2)

col4, col5 = st.columns(2)

with col4:
    SCC = st.selectbox("Pantau kalori?", ["yes", "no"])
    FAF = st.slider("Aktivitas fisik", 0, 3, 1)
    TUE = st.slider("Waktu layar", 0, 3, 1)

with col5:
    CALC = st.selectbox("Konsumsi alkohol", ["no", "Sometimes", "Frequently", "Always"])
    MTRANS = st.selectbox(
        "Transportasi",
        ["Automobile", "Motorbike", "Bike", "Public_Transportation", "Walking"]
    )

# ===============================
# PREDIKSI
# ===============================
st.markdown("---")

if st.button("🔍 Prediksi"):
    input_data = pd.DataFrame([{
        "Gender": Gender,
        "Age": Age,
        "Height": Height,
        "Weight": Weight,
        "family_history_with_overweight": family_history,
        "FAVC": FAVC,
        "FCVC": FCVC,
        "NCP": NCP,
        "CAEC": "Sometimes",  # default aman
        "SMOKE": "no",
        "CH2O": CH2O,
        "SCC": SCC,
        "FAF": FAF,
        "TUE": TUE,
        "CALC": CALC,
        "MTRANS": MTRANS
    }])

    # Encode
    for col, encoder in encoders.items():
        if col in input_data.columns:
            input_data[col] = encoder.transform(input_data[col])

    model = rf_model if model_choice == "Random Forest" else xgb_model
    pred = model.predict(input_data)[0]

    # Decode label
    label = encoders["TARGET"].inverse_transform([pred])[0]

    st.success(f"🎯 **Hasil Prediksi: {label}**")
