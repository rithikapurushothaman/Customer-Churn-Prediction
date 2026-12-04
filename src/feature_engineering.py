
import pandas as pd
import numpy as np


def create_customer_features(df):
    """
    Create additional customer features for churn analysis.

    Features:
    1. TenureGroup
    2. ServiceCount
    3. MonthlyChargeCategory
    4. CustomerProfile

    Returns:
        DataFrame with four additional features.
    """

    df_fe = df.copy()

    # Create Customer Tenure Groups
    df_fe["TenureGroup"] = pd.cut(
        df_fe["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["New", "Developing", "Established", "Loyal"]
    )

    # Create Customer Service Count
    service_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df_fe["ServiceCount"] = (
        df_fe[service_columns] == "Yes"
    ).sum(axis=1)

    # Create Monthly Charge Categories
    df_fe["MonthlyChargeCategory"] = pd.cut(
        df_fe["MonthlyCharges"],
        bins=[-np.inf, 35, 70, np.inf],
        labels=["Low", "Medium", "High"],
        right=True
    )

    # Create Customer Profile
    conditions = [
        (df_fe["Partner"] == "Yes") & (df_fe["Dependents"] == "Yes"),
        (df_fe["Partner"] == "Yes") & (df_fe["Dependents"] == "No"),
        (df_fe["Partner"] == "No") & (df_fe["Dependents"] == "Yes"),
        (df_fe["Partner"] == "No") & (df_fe["Dependents"] == "No")
    ]

    categories = [
        "Family",
        "Partner",
        "Dependent Household",
        "Individual"
    ]

    df_fe["CustomerProfile"] = np.select(
        conditions,
        categories,
        default="Unknown"
    )

    return df_fe
