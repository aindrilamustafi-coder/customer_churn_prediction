
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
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
# 2. CUSTOM CSS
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

div[data-testid="stMetric"] {
    background-color: #111B2E;
    border: 1px solid #26354A;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #5EEAD4;
}

div.stButton > button {
    background: linear-gradient(90deg, #0F9B8E, #14B8A6);
    color: white;
    border: none;
    border-radius: 9px;
    height: 48px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #0D9488;
    color: white;
}

.stProgress > div > div > div {
    background-color: #14B8A6;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL AND DATASET
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")


@st.cache_data
def load_dataset():

    possible_files = [
        "customer_churn.csv",
        "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    ]

    for filename in possible_files:

        if Path(filename).exists():

            data = pd.read_csv(filename)

            # Clean column names
            data.columns = data.columns.str.strip()

            # Clean churn column
            if "Churn" in data.columns:
                data["Churn"] = (
                    data["Churn"]
                    .astype(str)
                    .str.strip()
                    .str.title()
                )

            # Convert numerical columns
            for column in [
                "tenure",
                "MonthlyCharges",
                "TotalCharges"
            ]:

                if column in data.columns:

                    data[column] = pd.to_numeric(
                        data[column],
                        errors="coerce"
                    )

            return data

    raise FileNotFoundError(
        "Dataset not found. Upload customer_churn.csv "
        "to the same GitHub folder as app.py."
    )


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("## 📊 ChurnIQ")

    st.caption("CUSTOMER ANALYTICS PLATFORM")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Customer Prediction",
            "📈 Churn Analytics",
            "💡 Retention Insights"
        ]
    )

    st.divider()

    st.markdown("### About the project")

    st.write(
        "An interactive machine learning application "
        "that predicts customer churn using telecom "
        "customer information."
    )

    st.divider()

    st.caption(
        "Built with Python, Pandas, Scikit-learn and Streamlit"
    )


# ==========================================
# 5. MAIN HEADER
# ==========================================

st.markdown("""
<div class="main-header">

    <h1>Customer Churn Intelligence</h1>

    <p>
    Predict customer churn, explore customer behaviour
    and generate data-driven retention recommendations.
    </p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# 6. CUSTOMER PREDICTION PAGE
# ==========================================

if page == "🏠 Customer Prediction":

    st.markdown("## Customer Prediction")

    st.write(
        "Enter the customer's information below to estimate "
        "their likelihood of leaving the telecom service."
    )

    with st.form("customer_form"):

        # PERSONAL INFORMATION

        st.markdown("### 01 | Personal Information")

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

        st.markdown("### 02 | Account Information")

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

        st.markdown("### 03 | Services Subscribed")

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

        st.markdown("### 04 | Billing Information")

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
            "🔍 Predict Customer Churn",
            use_container_width=True
        )


    # ======================================
    # 7. PREDICTION LOGIC
    # ======================================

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

        try:

            model = load_model()

            prepared_customer = prepare_features(customer)

            probability = model.predict_proba(
                prepared_customer
            )[0][1]

            if probability < 0.20:
                risk = "Low"

            elif probability < 0.50:
                risk = "Medium"

            else:
                risk = "High"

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
                    "likelihood of leaving."
                )

            elif risk == "Medium":

                st.warning(
                    "MEDIUM RISK: This customer may require "
                    "additional attention."
                )

            else:

                st.success(
                    "LOW RISK: This customer has a relatively "
                    "low predicted likelihood of leaving."
                )

            # RETENTION RECOMMENDATIONS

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
                    "Continue providing good service and monitor satisfaction."
                )

            for tip in tips:
                st.markdown(f"- {tip}")

            # CUSTOMER PROFILE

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

                st.write(f"Monthly Charges: ${MonthlyCharges:.2f}")
                st.write(f"Total Charges: ${TotalCharges:.2f}")
                st.write(f"Payment Method: {PaymentMethod}")

            st.divider()

            st.caption(
                "Predictions are estimates generated by a trained "
                "machine learning model, not guarantees of actual behaviour."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# ==========================================
# 8. CHURN ANALYTICS DASHBOARD
# ==========================================

elif page == "📈 Churn Analytics":

    st.markdown("## 📈 Customer Churn Analytics")

    st.write(
        "Explore the customer dataset through interactive "
        "visualisations and statistical summaries."
    )

    try:

        df = load_dataset()

        required_columns = [
            "Churn",
            "Contract",
            "MonthlyCharges",
            "tenure"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:

            st.error(
                "Your dataset is missing these required columns: "
                + ", ".join(missing_columns)
            )

        else:

            # Remove rows with missing essential values
            analytics_df = df.dropna(
                subset=required_columns
            ).copy()

            # Only analyse valid churn labels
            analytics_df = analytics_df[
                analytics_df["Churn"].isin(["Yes", "No"])
            ]

            total_customers = len(analytics_df)

            churned_customers = len(
                analytics_df[
                    analytics_df["Churn"] == "Yes"
                ]
            )

            retained_customers = len(
                analytics_df[
                    analytics_df["Churn"] == "No"
                ]
            )

            churn_rate = (
                churned_customers / total_customers * 100
                if total_customers > 0 else 0
            )

            average_charges = analytics_df[
                "MonthlyCharges"
            ].mean()

            # ==================================
            # KEY PERFORMANCE INDICATORS
            # ==================================

            st.markdown("### Business Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Customers",
                f"{total_customers:,}"
            )

            col2.metric(
                "Churned Customers",
                f"{churned_customers:,}"
            )

            col3.metric(
                "Overall Churn Rate",
                f"{churn_rate:.2f}%"
            )

            col4.metric(
                "Average Monthly Charges",
                f"${average_charges:.2f}"
            )

            st.divider()

            # ==================================
            # GRAPH 1: CHURN DISTRIBUTION
            # ==================================

            st.markdown("### 1. Customer Churn Distribution")

            st.write(
                "Comparison of customers who stayed with the "
                "company and customers who left."
            )

            churn_counts = (
                analytics_df["Churn"]
                .value_counts()
                .reindex(["No", "Yes"], fill_value=0)
            )

            churn_chart = pd.DataFrame({
                "Number of Customers": churn_counts
            })

            st.bar_chart(
                churn_chart,
                color="#14B8A6"
            )

            st.caption(
                "No = Retained customers | Yes = Churned customers"
            )

            st.divider()

            # ==================================
            # GRAPH 2: CHURN BY CONTRACT
            # ==================================

            st.markdown("### 2. Churn Rate by Contract Type")

            st.write(
                "Compare the percentage of customers leaving "
                "under different contract types."
            )

            contract_churn = pd.crosstab(
                analytics_df["Contract"],
                analytics_df["Churn"],
                normalize="index"
            ) * 100

            if "Yes" in contract_churn.columns:

                contract_chart = contract_churn[
                    ["Yes"]
                ].rename(
                    columns={"Yes": "Churn Rate (%)"}
                )

                st.bar_chart(
                    contract_chart,
                    color="#F59E0B"
                )

                st.caption(
                    "A higher percentage indicates a higher churn rate "
                    "within that contract category."
                )

            st.divider()

            # ==================================
            # GRAPH 3: MONTHLY CHARGES
            # ==================================

            st.markdown("### 3. Average Monthly Charges by Churn Status")

            st.write(
                "Compare average monthly spending between "
                "retained and churned customers."
            )

            monthly_analysis = (
                analytics_df
                .groupby("Churn")["MonthlyCharges"]
                .mean()
                .reindex(["No", "Yes"])
                .dropna()
            )

            monthly_chart = pd.DataFrame({
                "Average Monthly Charges ($)": monthly_analysis
            })

            st.bar_chart(
                monthly_chart,
                color="#38BDF8"
            )

            st.divider()

            # ==================================
            # GRAPH 4: TENURE DISTRIBUTION
            # ==================================

            st.markdown("### 4. Customer Tenure Distribution")

            st.write(
                "Understand how long customers remain "
                "associated with the telecom company."
            )

            tenure_bins = [
                0, 12, 24, 36, 48, 60, 72, 120
            ]

            tenure_labels = [
                "0-12 months",
                "13-24 months",
                "25-36 months",
                "37-48 months",
                "49-60 months",
                "61-72 months",
                "73+ months"
            ]

            analytics_df["Tenure Group"] = pd.cut(
                analytics_df["tenure"],
                bins=tenure_bins,
                labels=tenure_labels,
                include_lowest=True
            )

            tenure_counts = (
                analytics_df["Tenure Group"]
                .value_counts()
                .reindex(tenure_labels, fill_value=0)
            )

            tenure_chart = pd.DataFrame({
                "Number of Customers": tenure_counts
            })

            st.bar_chart(
                tenure_chart,
                color="#A78BFA"
            )

            st.divider()

            # ==================================
            # ANALYTICS SUMMARY
            # ==================================

            st.markdown("### 5. Analytics Summary")

            highest_churn_contract = (
                contract_churn["Yes"].idxmax()
                if "Yes" in contract_churn.columns
                and not contract_churn.empty
                else "Unavailable"
            )

            highest_churn_rate = (
                contract_churn["Yes"].max()
                if "Yes" in contract_churn.columns
                and not contract_churn.empty
                else None
            )

            st.write(
                f"**Total customers analysed:** {total_customers:,}"
            )

            st.write(
                f"**Customers retained:** {retained_customers:,}"
            )

            st.write(
                f"**Customers churned:** {churned_customers:,}"
            )

            if highest_churn_rate is not None:

                st.write(
                    f"**Contract category with highest churn:** "
                    f"{highest_churn_contract} "
                    f"({highest_churn_rate:.2f}%)"
                )

            st.info(
                "These charts describe patterns in the historical "
                "dataset. They do not represent predictions for an "
                "individual customer."
            )

            # Optional raw data preview

            with st.expander("View Dataset Preview"):

                st.dataframe(
                    analytics_df.head(20),
                    use_container_width=True
                )

    except FileNotFoundError as e:

        st.error(str(e))

        st.info(
            "Upload customer_churn.csv to your GitHub repository "
            "in the same directory as app.py."
        )

    except Exception as e:

        st.error(f"Could not generate analytics: {e}")


# ==========================================
# 9. RETENTION INSIGHTS PAGE
# ==========================================

elif page == "💡 Retention Insights":

    st.markdown("## 💡 Customer Retention Insights")

    st.write(
        "Explore common customer churn patterns and "
        "possible strategies for improving retention."
    )

    st.markdown("### Important Factors to Monitor")

    insights = [
        (
            "Month-to-month contracts",
            "Customers on flexible monthly contracts may be more "
            "likely to leave than customers with longer commitments."
        ),
        (
            "Customer tenure",
            "New customers may require additional attention "
            "during their initial months."
        ),
        (
            "Technical support",
            "Poor support experiences can negatively affect "
            "customer satisfaction."
        ),
        (
            "Payment methods",
            "Payment behaviour can reveal useful patterns "
            "for customer retention analysis."
        ),
        (
            "Monthly charges",
            "Higher costs may influence customer decisions "
            "when compared with available alternatives."
        )
    ]

    for title, description in insights:

        with st.expander(title):

            st.write(description)

    st.divider()

    st.markdown("### Possible Retention Strategies")

    st.markdown("""
    - Introduce loyalty rewards for long-term customers.
    - Offer suitable discounts to customers considering cancellation.
    - Improve technical support and customer service.
    - Encourage longer-term contracts through attractive plans.
    - Monitor new customers during their initial months.
    - Use churn predictions to identify customers who may need attention.
    """)

    st.caption(
        "These are general business recommendations, not "
        "guaranteed outcomes from the machine learning model."
    )


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "ChurnIQ | Customer Churn Prediction and Analytics "
    "| Machine Learning Project"
)
