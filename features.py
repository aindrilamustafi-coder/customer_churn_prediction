
import pandas as pd

RAW_FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]


def prepare_features(df):

    df = df.copy()

    # Convert numerical columns
    df["tenure"] = pd.to_numeric(
        df["tenure"], errors="coerce"
    )

    df["MonthlyCharges"] = pd.to_numeric(
        df["MonthlyCharges"], errors="coerce"
    )

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Fill missing TotalCharges
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["MonthlyCharges"] * df["tenure"]
    )

    # Count additional services
    services = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["n_services"] = (
        df[services] == "Yes"
    ).sum(axis=1)

    # Average monthly charge
    df["avg_charge"] = (
        df["TotalCharges"] /
        (df["tenure"] + 1)
    )

    # Difference in charges
    df["charge_gap"] = (
        df["MonthlyCharges"] -
        df["avg_charge"]
    )

    return df[
        RAW_FEATURE_COLUMNS + [
            "n_services",
            "avg_charge",
            "charge_gap"
        ]
    ]
