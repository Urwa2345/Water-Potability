import streamlit as st
import numpy as np
import joblib

# ---------------- Page Config ----------------
st.set_page_config(page_title="Water Potability Predictor", page_icon="💧", layout="centered")

# ---------------- Load Model Artifacts ----------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    try:
        threshold = joblib.load("threshold.pkl")
    except FileNotFoundError:
        threshold = 0.5 
    return model, scaler, threshold

model, scaler, threshold = load_artifacts()

# ---------------- Styling ----------------
st.markdown("""
    <style>
    .main { background-color: #f7fbfd; }
    .stButton>button {
        background-color: #0e7490;
        color: white;
        border-radius: 8px;
        padding: 0.5em 2em;
        font-weight: 600;
        border: none;
    }
    .stButton>button:hover { background-color: #155e75; }
    </style>
""", unsafe_allow_html=True)

# ---------------- Header ----------------
st.title("💧 Water Potability Predictor")
st.markdown("Enter the water quality measurements below to check if the sample is predicted as **potable (safe to drink)**.")
st.divider()

# ---------------- Input Fields ----------------
col1, col2 = st.columns(2)

with col1:
    ph = st.number_input("pH Level", min_value=0.0, max_value=14.0, value=7.0, step=0.1,
                          help="Acidity/alkalinity scale (0–14). Neutral water is ~7.0")
    st.caption("Typical range: 0 – 14")

    hardness = st.number_input("Hardness (mg/L)", min_value=0.0, max_value=350.0, value=196.0, step=1.0,
                                help="Typical range: 47 – 323 mg/L")
    st.caption("Typical range: 47 – 323 mg/L")

    solids = st.number_input("Solids (ppm)", min_value=0.0, max_value=65000.0, value=20000.0, step=100.0,
                              help="Total dissolved solids. Typical range: 320 – 61,227 ppm")
    st.caption("Typical range: 320 – 61,227 ppm")

    chloramines = st.number_input("Chloramines (ppm)", min_value=0.0, max_value=15.0, value=7.0, step=0.1,
                                   help="Disinfectant level. Typical range: 0.35 – 13.5 ppm")
    st.caption("Typical range: 0.35 – 13.5 ppm")

    sulfate = st.number_input("Sulfate (mg/L)", min_value=0.0, max_value=500.0, value=333.0, step=1.0,
                               help="Typical range: 129 – 481 mg/L")
    st.caption("Typical range: 129 – 481 mg/L")

with col2:
    conductivity = st.number_input("Conductivity (μS/cm)", min_value=0.0, max_value=800.0, value=426.0, step=1.0,
                                    help="Typical range: 181 – 753 μS/cm")
    st.caption("Typical range: 181 – 753 μS/cm")

    organic_carbon = st.number_input("Organic Carbon (ppm)", min_value=0.0, max_value=30.0, value=14.0, step=0.1,
                                      help="Typical range: 2.2 – 28.3 ppm")
    st.caption("Typical range: 2.2 – 28.3 ppm")

    trihalomethanes = st.number_input("Trihalomethanes (μg/L)", min_value=0.0, max_value=130.0, value=66.0, step=0.5,
                                       help="Typical range: 0.7 – 124 μg/L")
    st.caption("Typical range: 0.7 – 124 μg/L")

    turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, max_value=8.0, value=4.0, step=0.1,
                                 help="Cloudiness of water. Typical range: 1.45 – 6.7 NTU")
    st.caption("Typical range: 1.45 – 6.7 NTU")

st.divider()

# ---------------- Predict Button ----------------
if st.button("🔍 Predict Potability", use_container_width=True):
    input_data = np.array([[ph, hardness, solids, chloramines, sulfate,
                             conductivity, organic_carbon, trihalomethanes, turbidity]])

    input_scaled = scaler.transform(input_data)
    prob = model.predict_proba(input_scaled)[:, 1][0]
    prediction = int(prob >= threshold)

    st.divider()
    if prediction == 1:
        st.success(f"✅ **Potable** — predicted safe to drink")
    else:
        st.error(f"⚠️ **Not Potable** — predicted unsafe to drink")

    st.metric("Model Confidence (Potable)", f"{prob*100:.1f}%")
    st.progress(float(prob))

    with st.expander("See input summary"):
        st.write({
            "pH": ph, "Hardness": hardness, "Solids": solids,
            "Chloramines": chloramines, "Sulfate": sulfate,
            "Conductivity": conductivity, "Organic Carbon": organic_carbon,
            "Trihalomethanes": trihalomethanes, "Turbidity": turbidity
        })

st.divider()
