
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_data(df):
    """
    Clean, encode, split and scale the Telco Customer Churn dataset.

    Returns:
        X_train, X_test, y_train, y_test, scaler
    """

    # Work on a copy of the original dataset
    df_clean = df.copy()

    # Convert TotalCharges to numeric
    df_clean["TotalCharges"] = pd.to_numeric(
        df_clean["TotalCharges"],
        errors="coerce"
    )

    # Handle missing TotalCharges values
    df_clean["TotalCharges"] = (
        df_clean["TotalCharges"].fillna(0)
    )

    # Remove customerID from modelling dataset
    df_model = df_clean.drop(columns=["customerID"])

    # Separate input features and target variable
    X = df_model.drop(columns=["Churn"])
    y = df_model["Churn"].map({"No": 0, "Yes": 1})

    # Identify categorical columns
    categorical_columns = (
        X.select_dtypes(include="str").columns.tolist()
    )

    # Apply One-Hot Encoding
    X_encoded = pd.get_dummies(
        X,
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create copies to avoid modifying the original data
    X_train = X_train.copy()
    X_test = X_test.copy()

    # Identify numerical columns to scale
    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    # Create StandardScaler
    scaler = StandardScaler()

    # Fit on training data and transform
    X_train[numerical_columns] = scaler.fit_transform(
        X_train[numerical_columns]
    )

    # Transform testing data using the same scaler
    X_test[numerical_columns] = scaler.transform(
        X_test[numerical_columns]
    )

    return X_train, X_test, y_train, y_test, scaler
