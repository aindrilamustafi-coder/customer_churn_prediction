
# ==========================================
# CUSTOMER CHURN PREDICTION PROJECT
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from features import prepare_features
import kagglehub
import os
import glob

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

path = kagglehub.dataset_download("blastchar/telco-customer-churn")

csv_file = glob.glob(os.path.join(path, "*.csv"))[0]

df = pd.read_csv(csv_file)

print(df.head())

print("\nDataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()


# ==========================================
# STEP 2: DATA CLEANING
# ==========================================

# Remove duplicate records

df = df.drop_duplicates()

# Remove customer ID because it is an identifier,
# not a useful predictive feature.

if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

# Convert TotalCharges into numerical format

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Convert Churn into binary values

df["Churn"] = (
    df["Churn"]
    .replace({"Yes": 1, "No": 0})
)

df["Churn"] = pd.to_numeric(
    df["Churn"],
    errors="coerce"
)

# Remove rows with missing target values

df = df.dropna(subset=["Churn"])

df["Churn"] = df["Churn"].astype(int)

print("\nMissing values:")
print(df.isnull().sum())


# ==========================================
# STEP 3: OVERALL CHURN RATE
# ==========================================

churn_rate = df["Churn"].mean()

print("\nOverall Churn Rate:",
      round(churn_rate * 100, 2), "%")


# ==========================================
# STEP 4: EXPLORATORY DATA ANALYSIS
# ==========================================

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

print("\nContract Distribution:")
print(df["Contract"].value_counts())

print("\nInternet Service Distribution:")
print(df["InternetService"].value_counts())


# Create binary churn column for analysis

df["Churn_binary"] = df["Churn"]


# ==========================================
# STEP 5: VISUALIZATION
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)


# GRAPH 1: Churn by Contract

contract = df.groupby("Contract").agg(
    churn_rate=("Churn_binary", "mean"),
    customers=("Churn_binary", "size")
)

contract = contract.sort_values(
    "churn_rate",
    ascending=False
)

bars = axes[0].bar(
    contract.index,
    contract["churn_rate"] * 100
)

axes[0].set_title("Churn Rate by Contract")
axes[0].set_xlabel("Contract Type")
axes[0].set_ylabel("Churn Rate (%)")
axes[0].set_ylim(0, 60)

axes[0].tick_params(
    axis="x",
    rotation=25
)

for bar, count in zip(
    bars, contract["customers"]
):

    axes[0].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 1,
        f"{bar.get_height():.1f}%\n(n={count})",
        ha="center",
        fontsize=9
    )


# GRAPH 2: Churn by Internet Service

internet = df.groupby("InternetService").agg(
    churn_rate=("Churn_binary", "mean"),
    customers=("Churn_binary", "size")
)

internet = internet.sort_values(
    "churn_rate",
    ascending=False
)

bars = axes[1].bar(
    internet.index,
    internet["churn_rate"] * 100
)

axes[1].set_title("Churn Rate by Internet Service")
axes[1].set_xlabel("Internet Service")
axes[1].set_ylabel("Churn Rate (%)")
axes[1].set_ylim(0, 60)

for bar, count in zip(
    bars, internet["customers"]
):

    axes[1].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 1,
        f"{bar.get_height():.1f}%\n(n={count})",
        ha="center",
        fontsize=9
    )


# GRAPH 3: Tenure Distribution

stayed = df[
    df["Churn_binary"] == 0
]["tenure"]

churned = df[
    df["Churn_binary"] == 1
]["tenure"]

axes[2].hist(
    stayed,
    bins=20,
    density=True,
    alpha=0.6,
    label="Stayed"
)

axes[2].hist(
    churned,
    bins=20,
    density=True,
    alpha=0.6,
    label="Churned"
)

axes[2].set_title("Tenure Distribution")
axes[2].set_xlabel("Tenure (Months)")
axes[2].set_ylabel("Density")

axes[2].legend()


plt.suptitle(
    "Customer Churn Analysis",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "churn_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# STEP 6: FEATURE ENGINEERING
# ==========================================

X = prepare_features(df)

y = df["Churn"]


print("\nEngineered Features:")
print(X.head())

print("\nFeature shape:")
print(X.shape)


# ==========================================
# STEP 7: TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# STEP 8: PREPROCESSING
# ==========================================

numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "n_services",
    "avg_charge",
    "charge_gap"
]

categorical_features = [
    col for col in X.columns
    if col not in numerical_features
]


# Numerical preprocessing

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


# Categorical preprocessing

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)


# Combine preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numerical_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)


# ==========================================
# STEP 9: MODEL TRAINING
# ==========================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),

        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)


print("\nTraining model...")

model.fit(X_train, y_train)

print("Model trained successfully!")


# ==========================================
# STEP 10: MODEL PREDICTION
# ==========================================

y_pred = model.predict(X_test)

y_probability = model.predict_proba(
    X_test
)[:, 1]


# ==========================================
# STEP 11: MODEL EVALUATION
# ==========================================

accuracy = accuracy_score(
    y_test, y_pred
)

precision = precision_score(
    y_test, y_pred,
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    zero_division=0
)

auc = roc_auc_score(
    y_test, y_probability
)


print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy, 4))

print("Precision:", round(precision, 4))

print("Recall:", round(recall, 4))

print("F1 Score:", round(f1, 4))

print("ROC AUC:", round(auc, 4))


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Stayed", "Churned"],
        zero_division=0
    )
)


# ==========================================
# STEP 12: CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Stayed", "Churned"]
)

display.plot()

plt.title("Customer Churn Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# STEP 13: BUSINESS INSIGHTS
# ==========================================

print("\n========== BUSINESS INSIGHTS ==========")


# Contract insights

print("\nChurn by Contract:")

print(
    df.groupby("Contract")["Churn"]
    .mean()
    .mul(100)
    .round(2)
)


# Internet insights

print("\nChurn by Internet Service:")

print(
    df.groupby("InternetService")["Churn"]
    .mean()
    .mul(100)
    .round(2)
)


# Tenure insights

print("\nAverage Tenure:")

print(
    df.groupby("Churn")["tenure"]
    .mean()
    .round(2)
)


# Payment method insights

print("\nChurn by Payment Method:")

print(
    df.groupby("PaymentMethod")["Churn"]
    .mean()
    .mul(100)
    .round(2)
)


# ==========================================
# STEP 14: RETENTION ACTIONS
# ==========================================

def suggest_action(row):

    tips = []

    if row["Contract"] == "Month-to-month":

        tips.append(
            "Offer a long-term contract discount"
        )

    if (
        row["TechSupport"] == "No"
        and row["InternetService"] != "No"
    ):

        tips.append(
            "Offer a free technical support trial"
        )

    if row["PaymentMethod"] == "Electronic check":

        tips.append(
            "Explore easier payment options"
        )

    if row["tenure"] < 12:

        tips.append(
            "Provide early customer loyalty benefits"
        )

    if not tips:

        tips.append(
            "Continue regular customer engagement"
        )

    return tips


print("\nExample Retention Recommendations:")

sample = df.head(5)

for _, row in sample.iterrows():

    print(
        suggest_action(row)
    )


# ==========================================
# STEP 15: SAVE TRAINED MODEL
# ==========================================

joblib.dump(
    model,
    "churn_model.pkl"
)

print("\nModel saved successfully!")

print("File created: churn_model.pkl")


# ==========================================
# PROJECT COMPLETED
# ==========================================

print("\nCustomer Churn Project Completed!")
