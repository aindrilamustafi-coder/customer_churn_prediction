
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from features import prepare_features


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ChurnIQ | Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E5E7EB;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #F8FAFC;
}

p, label {
    color: #CBD5E1;
}

div[data-testid="stMetric"] {
    background-color: #172337;
    border: 1px solid #26374D;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetric"] label {
    color: #94A3B8;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #2DD4BF;
}

.stButton > button {
    background-color: #0D9488;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #14B8A6;
    color: white;
}

[data-testid="stForm"] {
    background-color: #111D30;
    border: 1px solid #26374D;
    padding: 20px;
    border-radius: 12px;
}

hr {
    border-color: #26374D;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND EVALUATION RESULTS
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")


@st.cache_resource
def load_evaluation():
    return joblib.load("model_evaluation.pkl")


model = load_model()


# ==========================================
# LOAD DATASET FOR ANALYTICS
# ==========================================

@st.cache_data
def load_dataset():

    dataset_url = (
        "https://huggingface.co/spaces/Wenny/"
        "Telco-Customer-Churn/resolve/main/"
        "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    try:
        df = pd.read_csv(dataset_url)

        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

        df["Churn"] = df["Churn"].replace({
            "Yes": 1,
            "No": 0
        })

        df["Churn"] = pd.to_numeric(
            df["Churn"],
            errors="coerce"
        )

        df = df.dropna(subset=["Churn"])

        return df

    except Exception as e:
        st.error(f"Could not load analytics dataset: {e}")
        return None


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📊 ChurnIQ")

st.sidebar.markdown(
    "### Customer Analytics Platform"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Customer Prediction",
        "📈 Churn Analytics",
        "📊 Model Evaluation",
        "💡 Retention Insights"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Customer Churn Prediction System"
)


# ==========================================
# PAGE 1: CUSTOMER PREDICTION
# ==========================================

if page == "🏠 Customer Prediction":

    st.title("Customer Churn Prediction")

    st.write(
        "Enter customer details to estimate the probability "
        "of customer churn."
    )

    st.markdown("---")

    with st.form("customer_form"):

        st.subheader("Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

        with col2:
            SeniorCitizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col3:
            Partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

        col1, col2 = st.columns(2)

        with col1:
            Dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

        with col2:
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

        st.markdown("---")

        st.subheader("Services Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            PhoneService = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

        with col2:
            MultipleLines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

        with col3:
            InternetService = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        col1, col2 = st.columns(2)

        with col1:
            OnlineSecurity = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            OnlineBackup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            DeviceProtection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        with col2:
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

        st.markdown("---")

        st.subheader("Billing Information")

        col1, col2 = st.columns(2)

        with col1:
            Contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            PaperlessBilling = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        with col2:
            PaymentMethod = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        col1, col2 = st.columns(2)

        with col1:
            MonthlyCharges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

        with col2:
            TotalCharges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )


    # ======================================
    # MAKE PREDICTION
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

        customer_features = prepare_features(customer)

        probability = model.predict_proba(
            customer_features
        )[0][1]

        prediction = model.predict(
            customer_features
        )[0]

        st.markdown("---")

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:

            if probability < 0.20:
                risk = "Low"

            elif probability < 0.50:
                risk = "Medium"

            else:
                risk = "High"

            st.metric(
                "Churn Risk",
                risk
            )

        st.progress(float(probability))

        if prediction == 1:

            st.error(
                "This customer is predicted to churn."
            )

        else:

            st.success(
                "This customer is predicted to stay."
            )

        # Retention recommendations

        st.subheader("Recommended Retention Actions")

        recommendations = []

        if Contract == "Month-to-month":
            recommendations.append(
                "Offer a long-term contract discount."
            )

        if (
            TechSupport == "No"
            and InternetService != "No"
        ):
            recommendations.append(
                "Offer a free technical support trial."
            )

        if PaymentMethod == "Electronic check":
            recommendations.append(
                "Explore easier and more convenient payment options."
            )

        if tenure < 12:
            recommendations.append(
                "Provide early customer loyalty benefits."
            )

        if not recommendations:
            recommendations.append(
                "Continue regular customer engagement."
            )

        for tip in recommendations:
            st.write("• " + tip)


# ==========================================
# PAGE 2: CHURN ANALYTICS
# ==========================================

elif page == "📈 Churn Analytics":

    st.title("Customer Churn Analytics")

    st.write(
        "Explore customer behaviour and identify patterns "
        "associated with churn."
    )

    df = load_dataset()

    if df is not None:

        # KPI METRICS

        total_customers = len(df)

        churned_customers = int(
            df["Churn"].sum()
        )

        churn_rate = (
            churned_customers / total_customers
        ) * 100

        average_charges = df["MonthlyCharges"].mean()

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

        st.markdown("---")

        # GRAPH 1: CHURN DISTRIBUTION

        st.subheader("1. Customer Churn Distribution")

        churn_distribution = (
            df["Churn"]
            .value_counts()
            .rename(index={
                0: "Stayed",
                1: "Churned"
            })
        )

        st.bar_chart(churn_distribution)

        st.markdown("---")

        # GRAPH 2: CHURN BY CONTRACT

        st.subheader("2. Churn Rate by Contract")

        contract_churn = (
            df.groupby("Contract")["Churn"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
        )

        st.bar_chart(contract_churn)

        st.caption(
            "Percentage of customers who churned in each contract category."
        )

        st.markdown("---")

        # GRAPH 3: AVERAGE MONTHLY CHARGES

        st.subheader(
            "3. Average Monthly Charges by Churn Status"
        )

        charges_by_churn = (
            df.groupby("Churn")["MonthlyCharges"]
            .mean()
        )

        charges_by_churn.index = [
            "Stayed" if x == 0 else "Churned"
            for x in charges_by_churn.index
        ]

        st.bar_chart(charges_by_churn)

        st.markdown("---")

        # GRAPH 4: TENURE DISTRIBUTION

        st.subheader("4. Customer Tenure Distribution")

        df["Tenure Group"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 36, 48, 60, 72],
            labels=[
                "0-12 months",
                "13-24 months",
                "25-36 months",
                "37-48 months",
                "49-60 months",
                "61-72 months"
            ]
        )

        tenure_churn = pd.crosstab(
            df["Tenure Group"],
            df["Churn"],
            normalize="index"
        ) * 100

        tenure_churn = tenure_churn.rename(
            columns={
                0: "Stayed",
                1: "Churned"
            }
        )

        st.bar_chart(tenure_churn)

        st.caption(
            "Percentage of customers who stayed or churned "
            "across different tenure groups."
        )


# ==========================================
# PAGE 3: MODEL EVALUATION
# ==========================================

elif page == "📊 Model Evaluation":

    st.title("Model Evaluation Dashboard")

    st.write(
        "Evaluate the performance of the trained Logistic "
        "Regression model on the held-out test dataset."
    )

    try:

        evaluation = load_evaluation()

        # ----------------------------------
        # PERFORMANCE METRICS
        # ----------------------------------

        st.subheader("Model Performance Metrics")

        col1, col2, col3, col4, col5 = st.columns(5)

        col1.metric(
            "Accuracy",
            f"{evaluation['accuracy']:.2%}"
        )

        col2.metric(
            "Precision",
            f"{evaluation['precision']:.2%}"
        )

        col3.metric(
            "Recall",
            f"{evaluation['recall']:.2%}"
        )

        col4.metric(
            "F1 Score",
            f"{evaluation['f1']:.2%}"
        )

        col5.metric(
            "ROC-AUC",
            f"{evaluation['auc']:.2%}"
        )

        st.markdown("---")

        # ----------------------------------
        # CONFUSION MATRIX
        # ----------------------------------

        st.subheader("Confusion Matrix")

        cm = evaluation["confusion_matrix"]

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.imshow(
            cm,
            cmap="Blues"
        )

        ax.set_title("Customer Churn Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels([
            "Stayed",
            "Churned"
        ])

        ax.set_yticklabels([
            "Stayed",
            "Churned"
        ])

        for i in range(2):
            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=13
                )

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Rows represent actual customer outcomes. "
            "Columns represent model predictions."
        )

        st.markdown("---")

        # ----------------------------------
        # CLASSIFICATION REPORT
        # ----------------------------------

        st.subheader("Classification Report")

        report = pd.DataFrame(
            evaluation["classification_report"]
        ).transpose()

        st.dataframe(
            report.round(3),
            use_container_width=True
        )

        st.markdown("---")

        # ----------------------------------
        # ROC CURVE
        # ----------------------------------

        st.subheader("ROC Curve")

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.plot(
            evaluation["fpr"],
            evaluation["tpr"],
            label=f"ROC-AUC = {evaluation['auc']:.3f}"
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Random Classifier"
        )

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")

        ax.set_title(
            "Receiver Operating Characteristic Curve"
        )

        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("---")

        # ----------------------------------
        # FEATURE IMPORTANCE
        # ----------------------------------

        st.subheader("Top 15 Important Features")

        importance = (
            evaluation["feature_importance"]
            .head(15)
            .sort_values(
                "Importance",
                ascending=True
            )
        )

        chart_data = importance.set_index(
            "Feature"
        )[["Importance"]]

        st.bar_chart(chart_data)

        st.caption(
            "Feature importance is ranked using the absolute "
            "Logistic Regression coefficients. It describes "
            "model influence, not causation."
        )

        st.markdown("---")

        st.info(
            "The evaluation results are calculated using the "
            "held-out test data from the model training process."
        )

    except FileNotFoundError:

        st.error(
            "model_evaluation.pkl was not found. "
            "Run customer_churn.py again to generate it, "
            "then upload it to your GitHub repository."
        )

    except Exception as e:

        st.error(
            f"Could not load model evaluation results: {e}"
        )


# ==========================================
# PAGE 4: RETENTION INSIGHTS
# ==========================================

elif page == "💡 Retention Insights":

    st.title("Customer Retention Insights")

    st.write(
        "Business observations and possible actions "
        "to reduce customer churn."
    )

    st.markdown("---")

    st.subheader("1. Contract Type")

    st.write(
        "Month-to-month customers are generally more likely "
        "to churn than customers with longer contracts."
    )

    st.write(
        "Suggested action: Offer discounts and incentives "
        "for annual and two-year contracts."
    )

    st.markdown("---")

    st.subheader("2. Customer Tenure")

    st.write(
        "Customers in their early months may be more vulnerable "
        "to leaving the service."
    )

    st.write(
        "Suggested action: Introduce onboarding support "
        "and early loyalty benefits."
    )

    st.markdown("---")

    st.subheader("3. Technical Support")

    st.write(
        "Customers without technical support may experience "
        "more difficulties using the service."
    )

    st.write(
        "Suggested action: Offer free support trials "
        "and proactive assistance."
    )

    st.markdown("---")

    st.subheader("4. Payment Method")

    st.write(
        "Payment method can be associated with differences "
        "in customer churn behaviour."
    )

    st.write(
        "Suggested action: Encourage convenient automatic "
        "payment options."
    )

    st.markdown("---")

    st.caption(
        "These are general business recommendations based on "
        "observed patterns, not guaranteed causes of churn."
    )
