import streamlit as st
import pandas as pd
import joblib

from features import prepare_features

# -----------------------------
# 1. Page configuration
# -----------------------------

st.set_page_config(
    page_title="Customer Churn Predictor",
    layout="centered"
)


# -----------------------------
# 2. Load trained ML model
# -----------------------------

@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")


model = load_model()


# -----------------------------
# 3. Website heading
# -----------------------------

st.title("📊 Customer Churn Prediction")
st.write(
    "Predict whether a telecom customer is likely to leave "
    "the company using Machine Learning."
)

st.divider()


# -----------------------------
# 4. Customer information form
# -----------------------------

st.subheader("Enter Customer Details")

with st.form("customer_form"):

    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    SeniorCitizen = st.selectbox(
        "Senior Citizen", [0, 1]
    )

    Partner = st.selectbox(
        "Has Partner?", ["Yes", "No"]
    )

    Dependents = st.selectbox(
        "Has Dependents?", ["Yes", "No"]
    )

    tenure = st.number_input(
        "Tenure (months)", min_value=0, max_value=100, value=12
    )

    PhoneService = st.selectbox(
        "Phone Service", ["Yes", "No"]
    )

    MultipleLines = st.selectbox(
        "Multiple Lines", ["Yes", "No", "No phone service"]
    )

    InternetService = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    OnlineSecurity = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )

    OnlineBackup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )

    DeviceProtection = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )

    TechSupport = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )

    StreamingTV = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )

    StreamingMovies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )

    Contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    PaperlessBilling = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )

    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    MonthlyCharges = st.number_input(
        "Monthly Charges", min_value=0.0, value=70.0
    )

    TotalCharges = st.number_input(
        "Total Charges", min_value=0.0, value=840.0
    )

    submitted = st.form_submit_button(
        "Predict Customer Churn"
    )


# -----------------------------
# 5. Make prediction
# -----------------------------

if submitted:

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }])

    # Apply the same feature engineering used during training
    customer = prepare_features(customer)

    # Get churn probability
    probability = model.predict_proba(customer)[0][1]

    # Classify risk
    if probability < 0.20:
        risk = "Low"
    elif probability < 0.50:
        risk = "Medium"
    else:
        risk = "High"

    # Display results
    st.divider()
    st.subheader("Prediction Results")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    if risk == "High":
        st.error(f"High Churn Risk: {risk}")
    elif risk == "Medium":
        st.warning(f"Medium Churn Risk: {risk}")
    else:
        st.success(f"Low Churn Risk: {risk}")

    # -----------------------------
    # 6. Retention recommendations
    # -----------------------------

    st.subheader("Recommended Retention Actions")

    tips = []

    if Contract == "Month-to-month":
        tips.append(
            "Offer a discount for switching to a yearly contract."
        )

    if TechSupport == "No" and InternetService != "No":
        tips.append(
            "Offer a free technical support trial."
        )

    if PaymentMethod == "Electronic check":
        tips.append(
            "Encourage automatic bank transfer or credit card payments."
        )

    if tenure < 12:
        tips.append(
            "Provide special offers to improve early customer loyalty."
        )

    if not tips:
        tips.append(
            "Continue providing good service and monitor customer satisfaction."
        )

    for tip in tips:
        st.write("•", tip)

    st.divider()

    st.caption(
        "This prediction is generated using a trained Machine Learning model."
    )
