
import pandas as pd

from feature_engineering import create_customer_features

# Load the original dataset
df = pd.read_csv(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Apply feature engineering
df_fe = create_customer_features(df)

# Display the new features
new_features = [
    "TenureGroup",
    "ServiceCount",
    "MonthlyChargeCategory",
    "CustomerProfile"
]

print("New Feature Columns:")
print(df_fe[new_features].head())

print("\nDataset Shape:")
print(df_fe.shape)

print("\nMissing Values in New Features:")
print(df_fe[new_features].isnull().sum())
