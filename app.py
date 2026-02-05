import streamlit as st
import numpy as np
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Pass / Fail Predictor",
    page_icon="📘",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
model = joblib.load("knn_model.pkl")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #020617;
}
.card {
    background-color: #020617;
    padding: 35px;
    border-radius: 16px;
    box-shadow: 0px 0px 25px rgba(59,130,246,0.35);
}
.title {
    text-align: center;
    font-size: 36px;
    color: #3b82f6;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #cbd5f5;
    margin-bottom: 25px;
}
.result-pass {
    color: #22c55e;
    font-size: 26px;
    text-align: center;
    font-weight: bold;
}
.result-fail {
    color: #ef4444;
    font-size: 26px;
    text-align: center;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- UI ----------------
st.markdown("<div class='card'>", unsafe_allow_html=True)

st.markdown("<div class='title'>📘 Pass / Fail Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Predict result based on hours studied</div>", unsafe_allow_html=True)

# ---------------- INPUT ----------------
hours = st.number_input(
    "📚 Enter Hours Studied",
    min_value=0.0,
    max_value=24.0,
    step=0.5
)

# ---------------- PREDICTION ----------------
if st.button("🎯 Predict Result"):
    input_data = np.array([[hours]])
    prediction = model.predict(input_data)[0]

    if prediction == "Pass":
        st.markdown("<div class='result-pass'>✅ PASS</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result-fail'>❌ FAIL</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
