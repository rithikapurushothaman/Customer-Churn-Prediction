
import pandas as pd

from data_preprocessing import prepare_data

# Load original dataset
df = pd.read_csv(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Apply preprocessing
X_train, X_test, y_train, y_test, scaler = prepare_data(df)

# Display dataset shapes
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# Verify target distribution
print("\nTraining Churn Distribution:")
print(y_train.value_counts())

print("\nTesting Churn Distribution:")
print(y_test.value_counts())

# Verify numerical feature scaling
numerical_columns = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

print("\nTraining Numerical Feature Summary:")
print(X_train[numerical_columns].describe().round(2))

print("\nTesting Numerical Feature Summary:")
print(X_test[numerical_columns].describe().round(2))
