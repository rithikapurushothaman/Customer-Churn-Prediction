
import pandas as pd

from customer_segmentation import create_risk_categories

# Create sample customer churn probabilities
sample_data = pd.DataFrame({
    "Churn_Probability": [0.85, 0.60, 0.45, 0.30, 0.20, 0.05]
})

# Assign risk categories
risk_df = create_risk_categories(sample_data)

# Display results
print("Customer Risk Categories:")
print(risk_df)

print("\nRisk Category Distribution:")
print(risk_df["Risk_Category"].value_counts())
