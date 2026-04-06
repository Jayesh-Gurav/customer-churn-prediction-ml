import streamlit as st
import joblib
import numpy as np
import json
from streamlit_lottie import st_lottie

# ==============================
# Page Config
# ==============================
st.set_page_config(page_title="Churn Prediction", page_icon="📊", layout="wide")

# ==============================
# Custom CSS
# ==============================
st.markdown("""
<style>
.stButton>button {
    background-color: #4CAF50;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# Load Model
# ==============================
model = joblib.load("churn_retention.pkl")
scaler = joblib.load("scale.pkl")

# ==============================
# Animation
# ==============================
def load_lottie(filepath):
    with open(filepath, "r") as f:
        return json.load(f)

lottie = load_lottie("animation.json")

# ==============================
# Header
# ==============================
col1, col2 = st.columns([2,1])

with col1:
    st.title("🏦 Customer Churn Prediction")
    st.markdown("Predict whether a customer will **churn or stay**")

with col2:
    st_lottie(lottie, height=150)

st.markdown("---")

# ==============================
# Sidebar Inputs
# ==============================
st.sidebar.header("📥 Enter Customer Details")

credit_score = st.sidebar.number_input("Credit Score", 300, 900)
age = st.sidebar.number_input("Age", 18, 100)
tenure = st.sidebar.number_input("Tenure", 0, 50)
balance = st.sidebar.number_input("Balance", 0.0)
num_products = st.sidebar.number_input("Number of Products", 1, 10)
salary = st.sidebar.number_input("Estimated Salary", 0.0)
points = st.sidebar.number_input("Point Earned", 0)

has_card = st.sidebar.selectbox("Has Credit Card", [0,1])
is_active = st.sidebar.selectbox("Is Active Member", [0,1])

satisfaction = st.sidebar.slider("Satisfaction Score", 1, 5)

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
geography = st.sidebar.selectbox("Geography", ["France", "Germany", "Spain"])
card_type = st.sidebar.selectbox("Card Type", ["Diamond", "Gold", "Platinum", "Silver"])

# ==============================
# Label Encoding (MATCH TRAINING)
# ==============================

# Gender
gender = 1 if gender == "Male" else 0

# Geography
geo_map = {"France":0, "Germany":1, "Spain":2}
geography = geo_map[geography]

# Card Type
card_map = {"Diamond":0, "Gold":1, "Platinum":2, "Silver":3}
card_type = card_map[card_type]

# ==============================
# Prediction
# ==============================
if st.button("🔍 Predict Churn"):

    with st.spinner("Analyzing..."):

        input_data = np.array([[credit_score, geography, gender, age, tenure,
                                balance, num_products, has_card, is_active,
                                salary, satisfaction, card_type, points]])

        scaled_input = scaler.transform(input_data)

        prediction = model.predict(scaled_input)[0]
        prob = model.predict_proba(scaled_input)[0][1]

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("⚠️ Customer is likely to CHURN")
        else:
            st.success("✅ Customer will be RETAINED")

    with col2:
        st.metric("Churn Probability", f"{prob:.2%}")

    st.progress(int(prob * 100))

    st.markdown("### 📊 Insight")

    if prob > 0.7:
        st.warning("High risk customer — immediate action needed.")
    elif prob > 0.4:
        st.info("Moderate risk — monitor closely.")
    else:
        st.success("Low risk — stable customer.")
