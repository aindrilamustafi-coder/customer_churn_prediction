import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc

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

@st.cache_resource
def load_evaluation():
    return joblib.load("model_evaluation.pkl")


@st.cache_data
def load_dataset():

    dataset_url = "https://huggingface.co/spaces/Wenny/Telco-Customer-Churn/resolve/main/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    data = pd.read_csv(dataset_url)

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


# ==========================================
# 3B. HELPER FUNCTIONS (REALISM FIXES)
# ==========================================

INTERNET_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]


def get_risk_level(probability):
    """Convert churn probability into a risk label."""

    if probability < 0.30:
        return "Low"
    elif probability < 0.60:
        return "Medium"
    return "High"


def make_profile_consistent(data):
    """
    Fix combinations that cannot exist in the real dataset,
    for example 'Phone Service = No' with 'Multiple Lines = Yes'.
    Returns the corrected data and a list of notes about what changed.
    """

    notes = []

    # Phone service rules
    if data["PhoneService"] == "No":
        if data["MultipleLines"] != "No phone service":
            notes.append(
                "Phone Service is 'No', so Multiple Lines was set to "
                "'No phone service'."
            )
        data["MultipleLines"] = "No phone service"

    elif data["MultipleLines"] == "No phone service":
        data["MultipleLines"] = "No"
        notes.append(
            "Phone Service is 'Yes', so Multiple Lines was set to 'No'."
        )

    # Internet service rules
    if data["InternetService"] == "No":
        changed = False
        for column in INTERNET_ADDON_COLUMNS:
            if data[column] != "No internet service":
                changed = True
            data[column] = "No internet service"
        if changed:
            notes.append(
                "Internet Service is 'No', so all internet add-ons were "
                "set to 'No internet service'."
            )

    else:
        changed = False
        for column in INTERNET_ADDON_COLUMNS:
            if data[column] == "No internet service":
                data[column] = "No"
                changed = True
        if changed:
            notes.append(
                "The customer has internet, so add-ons marked "
                "'No internet service' were set to 'No'."
            )

    return data, notes


def _normalise_evaluation(raw):
    """Turn whatever was saved in model_evaluation.pkl into a plain dict
    with lower-case keys, so the page works with different layouts."""

    if isinstance(raw, dict):
        items = raw
    elif hasattr(raw, "__dict__"):
        items = vars(raw)
    else:
        return {}

    return {str(k).strip().lower(): v for k, v in items.items()}


def _find(evaluation, names):
    """Return the first value whose key matches one of the given names."""

    for name in names:
        if name in evaluation and evaluation[name] is not None:
            return evaluation[name]
    return None


def get_confusion_matrix(evaluation):

    cm = _find(evaluation, [
        "confusion_matrix", "conf_matrix", "confusion", "cm"
    ])

    if cm is not None:
        return np.array(cm)

    y_true = _find(evaluation, ["y_test", "y_true", "actual"])
    y_pred = _find(evaluation, ["y_pred", "predictions", "predicted"])

    if y_true is not None and y_pred is not None:
        return confusion_matrix(y_true, y_pred)

    return None


def get_roc_data(evaluation):
    """Return (fpr, tpr, auc) or None."""

    fpr = _find(evaluation, ["fpr"])
    tpr = _find(evaluation, ["tpr"])
    auc_value = _find(evaluation, [
        "roc_auc", "auc", "roc_auc_score", "auc_score"
    ])

    if fpr is not None and tpr is not None:
        fpr, tpr = np.array(fpr), np.array(tpr)
        if auc_value is None:
            auc_value = auc(fpr, tpr)
        return fpr, tpr, float(auc_value)

    y_true = _find(evaluation, ["y_test", "y_true", "actual"])
    y_prob = _find(evaluation, [
        "y_prob", "y_proba", "y_pred_proba", "y_scores",
        "y_score", "probabilities", "probs"
    ])

    if y_true is not None and y_prob is not None:
        y_prob = np.array(y_prob)
        if y_prob.ndim == 2:
            y_prob = y_prob[:, 1]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        return fpr, tpr, float(auc(fpr, tpr))

    return None


def get_feature_importance(evaluation):
    """Return a Series of importance values indexed by feature name."""

    importance = _find(evaluation, [
        "feature_importance", "feature_importances",
        "importance", "importances", "top_features"
    ])

    if importance is not None:

        if isinstance(importance, pd.DataFrame):
            frame = importance.copy()
            name_col = next(
                (c for c in frame.columns
                 if str(c).lower() in ("feature", "features", "name")),
                frame.columns[0]
            )
            value_col = next(
                (c for c in frame.columns if c != name_col
                 and pd.api.types.is_numeric_dtype(frame[c])),
                None
            )
            if value_col is not None:
                return frame.set_index(name_col)[value_col]

        if isinstance(importance, pd.Series):
            return importance

        if isinstance(importance, dict):
            return pd.Series(importance)

        names = _find(evaluation, [
            "feature_names", "features", "columns"
        ])
        if names is not None:
            return pd.Series(np.array(importance).ravel(), index=names)

    # Fallback: read logistic regression coefficients from the model
    try:
        model = load_model()
        estimator = model.steps[-1][1] if hasattr(model, "steps") else model
        names = model[:-1].get_feature_names_out()
        coefficients = np.array(estimator.coef_).ravel()
        return pd.Series(coefficients, index=names)
    except Exception:
        return None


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
            "📊 Model Evaluation",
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
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with c3:
            Partner = st.selectbox(
                "Has Partner?", ["Yes", "No"], index=1
            )

        with c4:
            Dependents = st.selectbox(
                "Has Dependents?", ["Yes", "No"], index=1
            )

        st.divider()

        # ACCOUNT INFORMATION

        st.markdown("### 02 | Account Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            # The dataset ranges from 0 to 72 months
            tenure = st.number_input(
                "Tenure (months)",
                min_value=1,
                max_value=72,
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

        st.caption(
            "Options that do not apply are adjusted automatically "
            "(for example, no internet means no internet add-ons)."
        )

        c1, c2 = st.columns(2)

        with c1:

            PhoneService = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            MultipleLines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"],
                index=1
            )

            InternetService = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"],
                index=1
            )

            OnlineSecurity = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"],
                index=1
            )

            OnlineBackup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"],
                index=1
            )

        with c2:

            DeviceProtection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"],
                index=1
            )

            TechSupport = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"],
                index=1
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

        c1, c2 = st.columns(2)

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

            # The dataset ranges from about $18 to $119
            MonthlyCharges = st.number_input(
                "Monthly Charges ($)",
                min_value=18.0,
                max_value=120.0,
                value=85.0,
                step=1.0
            )

        st.caption(
            "Total Charges are calculated automatically as "
            "Tenure × Monthly Charges, so the values always match."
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

        # Total charges are calculated, not typed in,
        # so they can never contradict tenure and monthly charges.
        TotalCharges = round(tenure * MonthlyCharges, 2)

        customer_data = {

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

        }

        # Fix impossible combinations before predicting
        customer_data, adjustment_notes = make_profile_consistent(
            customer_data
        )

        # Keep the displayed values in sync with what the model receives
        InternetService = customer_data["InternetService"]
        TechSupport = customer_data["TechSupport"]
        OnlineSecurity = customer_data["OnlineSecurity"]

        customer = pd.DataFrame([customer_data])

        try:

            model = load_model()

            prepared_customer = prepare_features(customer)

            probability = model.predict_proba(
                prepared_customer
            )[0][1]

            risk = get_risk_level(probability)

            st.divider()

            st.markdown("## Prediction Results")

            st.caption(
                "Machine learning analysis of the submitted customer profile."
            )

            if adjustment_notes:
                for note in adjustment_notes:
                    st.info(note)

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

            # Progress bar colour matches the risk level
            bar_colors = {
                "Low": "#22C55E",
                "Medium": "#F59E0B",
                "High": "#EF4444"
            }

            st.markdown(
                f"""
                <style>
                .stProgress > div > div > div > div {{
                    background-color: {bar_colors[risk]} !important;
                }}
                div[data-testid="stProgress"] div[role="progressbar"] > div {{
                    background-color: {bar_colors[risk]} !important;
                }}
                </style>
                """,
                unsafe_allow_html=True
            )

            st.progress(float(probability))

            st.caption(
                f"{probability * 100:.2f}% estimated probability "
                "of churn according to the trained model."
            )

            if risk == "High":

                st.error(
                    "HIGH RISK: This customer is predicted to churn "
                    "and has a high likelihood of leaving."
                )

            elif risk == "Medium":

                if probability >= 0.5:
                    st.warning(
                        "MEDIUM RISK: This customer is leaning towards "
                        "leaving and needs attention."
                    )
                else:
                    st.warning(
                        "MEDIUM RISK: This customer is predicted to stay, "
                        "but is worth monitoring."
                    )

            else:

                st.success(
                    "LOW RISK: This customer is predicted to stay and has "
                    "a low likelihood of leaving."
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

            if OnlineSecurity == "No" and InternetService != "No":
                tips.append(
                    "Offer a free online security trial."
                )

            if InternetService == "Fiber optic" and MonthlyCharges > 80:
                tips.append(
                    "Review pricing or bundle offers, as fiber customers "
                    "with high bills are more likely to leave."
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

            if risk == "Low":
                st.write(
                    "This customer is low risk. Suggested light-touch actions:"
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
# 8B. MODEL EVALUATION PAGE
# ==========================================

elif page == "📊 Model Evaluation":

    st.markdown("## 📊 Model Evaluation")

    st.write(
        "Review how well the trained model performs on "
        "held-out test data."
    )

    try:

        evaluation = _normalise_evaluation(load_evaluation())

        cm = get_confusion_matrix(evaluation)
        roc_data = get_roc_data(evaluation)
        importance = get_feature_importance(evaluation)

        if cm is None and roc_data is None and importance is None:

            st.warning(
                "model_evaluation.pkl was loaded, but its contents "
                "were not recognised."
            )
            st.write("Keys found in the file:", list(evaluation.keys()))

        # ----------------------------------
        # SUMMARY METRICS (from confusion matrix)
        # ----------------------------------

        if cm is not None and cm.shape == (2, 2):

            tn, fp, fn, tp = cm.ravel()
            total = tn + fp + fn + tp

            accuracy = (tp + tn) / total if total else 0
            precision = tp / (tp + fp) if (tp + fp) else 0
            recall = tp / (tp + fn) if (tp + fn) else 0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) else 0
            )

            m1, m2, m3, m4 = st.columns(4)

            m1.metric("Accuracy", f"{accuracy * 100:.1f}%")
            m2.metric("Precision (Churn)", f"{precision * 100:.1f}%")
            m3.metric("Recall (Churn)", f"{recall * 100:.1f}%")
            m4.metric("F1-Score", f"{f1 * 100:.1f}%")

            st.divider()

        # ----------------------------------
        # CONFUSION MATRIX
        # ----------------------------------

        if cm is not None:

            st.markdown("### 1. Confusion Matrix")

            fig, ax = plt.subplots(figsize=(5, 4))

            ax.imshow(cm, cmap="Blues")

            labels = ["Stayed", "Churned"]
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(labels)
            ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("Actual Label")
            ax.set_title("Customer Churn Confusion Matrix")

            threshold = cm.max() / 2

            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(
                        j, i, f"{cm[i, j]}",
                        ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > threshold else "black"
                    )

            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
              st.pyplot(fig)
            plt.close(fig)
            

            st.caption(
                "Rows show actual customers and columns show the "
                "model's predictions."
            )

            st.divider()

        # ----------------------------------
        # ROC CURVE
        # ----------------------------------

        if roc_data is not None:

            fpr, tpr, roc_auc_value = roc_data

            st.markdown("### 2. ROC Curve")

            fig, ax = plt.subplots(figsize=(6, 5))

            ax.plot(
                fpr, tpr, linewidth=2,
                label=f"ROC-AUC = {roc_auc_value:.3f}"
            )
            ax.plot(
                [0, 1], [0, 1], linestyle="--", color="darkorange",
                label="Random Classifier"
            )
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve")
            ax.legend(loc="lower right")

            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "A higher ROC-AUC means the model is better at "
                "separating customers who leave from those who stay."
            )

            st.divider()

        # ----------------------------------
        # FEATURE IMPORTANCE
        # ----------------------------------

        if importance is not None:

            st.markdown("### 3. Top 15 Important Features")

            top_features = (
                importance
                .abs()
                .sort_values(ascending=False)
                .head(15)
            )

            st.bar_chart(
                pd.DataFrame({"Importance": top_features}),
                color="#7DD3FC"
            )

            st.caption(
                "Feature importance is ranked using the absolute "
                "Logistic Regression coefficients. It describes model "
                "influence, not cause and effect."
            )

            st.divider()

        st.info(
            "The evaluation results are calculated using the "
            "held-out test data from the model training process."
        )

    except FileNotFoundError:

        st.error(
            "model_evaluation.pkl was not found. Keep it in the same "
            "folder as app.py."
        )

    except Exception as e:

        st.error(f"Could not load model evaluation: {e}")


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
