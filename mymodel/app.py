import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Bank Churn Prediction",
    page_icon="🗄️",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    try:
        return joblib.load('Churn_Modelling.joblib')
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

model = load_model()

st.title("🗄️ Bank Customer Churn Prediction")
st.write("Fill the customer details to predict whether they will **exit the bank** or not.")

col1, col2 = st.columns(2)


with col1:
    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, step=1)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=18, max_value=100, step=1)
    tenure = st.number_input("Tenure (Years with Bank)", min_value=0, max_value=10, step=1)

with col2:
    balance = st.number_input("Account Balance", min_value=0.0, step=100.0, format="%.2f")
    num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
    has_crcard = st.selectbox("Has Credit Card?", ["Yes", "No"])
    is_active = st.selectbox("Is Active Member?", ["Yes", "No"])
    salary = st.number_input("Estimated Salary", min_value=0.0, step=100.0, format="%.2f")

# Convert Yes/No to 1/0
has_crcard = 1 if has_crcard == "Yes" else 0
is_active = 1 if is_active == "Yes" else 0

features = np.array([
credit_score,
geography,
gender,
age,
tenure,
balance,
num_products,
has_crcard,
is_active,
salary 
]).reshape(1, -1)


geography_encoder=Geography_encoder(geography)
gender_encoder=Gender_encoder(gender)

if st.button("Predict"):
    input_data=np.array([[credit_score,
    geography,
    gender,
    age,
    tenure,
    balance,
    num_products,
    has_crcard,
    is_active,
    salary 
        ]])
    
    
    prediction = model.predict(input_data) #Something is wrong here ASK!!

    if prediction[0] == 1:
        st.error("⚠️ The customer is likely to **Exit** the bank.")
    else:
        st.success("✅ The customer is **Not likely to Exit** the bank.")
