
import pandas as pd


def assign_risk(probability):
    """
    Assign a customer risk category based on churn probability.

    High Risk: >= 0.60
    Medium Risk: >= 0.30 and < 0.60
    Low Risk: < 0.30
    """

    if probability >= 0.60:
        return "High Risk"
    elif probability >= 0.30:
        return "Medium Risk"
    else:
        return "Low Risk"


def create_risk_categories(df):
    """
    Add a Risk_Category column based on Churn_Probability.

    Returns:
        DataFrame containing the assigned customer risk categories.
    """

    risk_df = df.copy()

    risk_df["Risk_Category"] = (
        risk_df["Churn_Probability"].apply(assign_risk)
    )

    return risk_df
