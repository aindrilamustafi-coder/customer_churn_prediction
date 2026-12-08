
import streamlit as st
import pandas as pd
import joblib

from features import prepare_features


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ChurnIQ | Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM DESIGN / CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E5E7EB;
}

[data-testid="stSidebar"] {
    background-color: #111B2E;
    border-right: 1px solid #26354A;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1;
}

.main-header {
    background: linear-gradient(120deg, #142B3D, #123B43);
    padding: 30px;
    border-radius: 16px;
    border: 1px solid #24616A;
    margin-bottom: 25px;
}

.main-header h1 {
    font-size: 34px;
    margin-bottom: 8px;
    color: #F0FDFA !important;
}

.main-header p {
    color: #A7C7C9;
    margin-bottom: 0;
}

.section-card {
    background-color: #111B2E;
    border: 1px solid #26354A;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 18px;
}

.section-title {
    color: #5EEAD4;
    font-size: 19px;
    font-weight: 600;
    margin-bottom: 15px;
}

div.stButton > button {
    background: linear-gradient(90deg, #0F9B8E, #14B8A6);
    color: white;
    border: none;
    border-radius: 9px;
    height: 48px;
    font-weight: 600;
    font-size: 16px;
    width: 100%;
}

div.stButton > button:hover {
    background: #0D9488;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background-color: #111B2E;
    border: 1px solid #26354A;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #5EEAD4;
}

div[data-testid="stForm"] {
    border: none;
}

.stProgress > div > div > div {
    background-color: #14B8A6;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")


try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.stop()


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 📊 ChurnIQ")

    st.caption("CUSTOMER ANALYTICS PLATFORM")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠 Customer Prediction")
    st.markdown("📈 Churn Analytics")
    st.markdown("💡 Retention Insights")

    st.divider()

    st.markdown("### About the project")

    st.write(
        "An interactive machine learning application "
        "that predicts customer churn using telecom "
        "customer information."
    )

    st.divider()

    st.caption("Built with Python, Pandas, Scikit-learn and Streamlit")


# ==========================================
# 5. MAIN HEADER
# ==========================================

st.markdown("""
<div class="main-header">

    <h1>Customer Churn Intelligence</h1>

    <p>
    Predict customer churn, identify at-risk customers
    and generate data-driven retention recommendations.
    </p>

</div>
""", unsafe_allow_html=True)


st.markdown("### Customer Prediction")

st.write(
    "Enter the customer's information below to estimate "
    "their likelihood of leaving the telecom service."
)


# ==========================================
# 6. CUSTOMER INPUT FORM
# ==========================================

with st.form("customer_form"):

    # PERSONAL INFORMATION

    st.markdown(
        '<div class="section-title">01 | Personal Information</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

    with c2:
        SeniorCitizen = st.selectbox(
            "Senior Citizen", [0, 1]
        )

    with c3:
        Partner = st.selectbox(
            "Has Partner?", ["Yes", "No"]
        )

    with c4:
        Dependents = st.selectbox(
            "Has Dependents?", ["Yes", "No"]
        )

    st.divider()

    # ACCOUNT INFORMATION

    st.markdown(
        '<div class="section-title">02 | Account Information</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=100,
            value=12
        )

    with c2:
        Contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    with c3:
        PaperlessBilling = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

    st.divider()

    # SERVICE INFORMATION

    st.markdown(
        '<div class="section-title">03 | Services Subscribed</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:

        PhoneService = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        MultipleLines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        InternetService = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        OnlineSecurity = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        OnlineBackup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with c2:

        DeviceProtection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        TechSupport = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        StreamingTV = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        StreamingMovies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    # BILLING INFORMATION

    st.markdown(
        '<div class="section-title">04 | Billing Information</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        PaymentMethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with c2:

        MonthlyCharges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

    with c3:

        TotalCharges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0,
            step=1.0
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍  Predict Customer Churn",
        use_container_width=True
    )


# ==========================================
# 7. MACHINE LEARNING PREDICTION
# ==========================================

if submitted:

    if TotalCharges < MonthlyCharges * tenure:
        st.warning(
            "Total Charges appear lower than Monthly Charges "
            "multiplied by Tenure. Please verify the values."
        )

    else:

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

        try:

            customer = prepare_features(customer)

            probability = model.predict_proba(customer)[0][1]

            if probability < 0.20:
                risk = "Low"
                result_color = "success"

            elif probability < 0.50:
                risk = "Medium"
                result_color = "warning"

            else:
                risk = "High"
                result_color = "error"

            # ==================================
            # 8. PREDICTION DASHBOARD
            # ==================================

            st.divider()

            st.markdown("## Prediction Results")

            st.caption(
                "Machine learning analysis of the submitted customer profile."
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Risk Classification",
                    risk
                )

            with col3:
                st.metric(
                    "Customer Tenure",
                    f"{tenure} months"
                )

            st.markdown("### Churn Probability Indicator")

            st.progress(float(probability))

            st.caption(
                f"{probability * 100:.2f}% estimated probability "
                "of churn according to the trained model."
            )

            if risk == "High":

                st.error(
                    "HIGH RISK: This customer has a high predicted "
                    "likelihood of leaving the company."
                )

            elif risk == "Medium":

                st.warning(
                    "MEDIUM RISK: This customer may require "
                    "additional attention and monitoring."
                )

            else:

                st.success(
                    "LOW RISK: This customer has a relatively "
                    "low predicted likelihood of leaving."
                )

            # ==================================
            # 9. RETENTION RECOMMENDATIONS
            # ==================================

            st.divider()

            st.markdown("## Retention Recommendations")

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
                st.markdown(f"- {tip}")

            # ==================================
            # 10. CUSTOMER PROFILE SUMMARY
            # ==================================

            st.divider()

            st.markdown("## Customer Profile Summary")

            summary1, summary2 = st.columns(2)

            with summary1:

                st.markdown("**Account Details**")

                st.write(f"Contract: {Contract}")
                st.write(f"Tenure: {tenure} months")
                st.write(f"Internet Service: {InternetService}")

            with summary2:

                st.markdown("**Billing Details**")

                st.write(
                    f"Monthly Charges: ${MonthlyCharges:.2f}"
                )

                st.write(
                    f"Total Charges: ${TotalCharges:.2f}"
                )

                st.write(
                    f"Payment Method: {PaymentMethod}"
                )

            st.divider()

            st.caption(
                "ChurnIQ | Predictions are estimates generated by "
                "a trained machine learning model, not guarantees "
                "of actual customer behaviour."
            )

        except Exception as e:

            st.error(
                f"Prediction failed. Please check your inputs and model: {e}"
            )


# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "Customer Churn Prediction | Machine Learning Project"
)
