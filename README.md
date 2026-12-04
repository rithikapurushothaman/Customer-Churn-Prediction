# Customer-Churn-Prediction
Customer Churn Prediction, Risk Segmentation &amp; Retention Strategy

# Customer Churn Prediction, Risk Segmentation & Retention Strategy

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Understanding why customers leave and identifying those who are likely to discontinue their services can help businesses improve customer retention.

This project focuses on analysing customer behaviour, identifying churn patterns, developing machine learning models to predict customer churn, and segmenting customers based on their probability of leaving.

Using the IBM Telco Customer Churn dataset, the project follows an end-to-end data science workflow, from data cleaning and exploratory analysis to predictive modelling and business recommendations.

## Business Objectives

- Understand customer characteristics and factors associated with churn.
- Perform data cleaning, preprocessing, and exploratory data analysis.
- Identify important patterns and relationships in customer behaviour.
- Build and compare machine learning models for churn prediction.
- Segment customers into high-, medium-, and low-risk categories.
- Develop data-driven customer retention strategies.

## Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** [Kaggle – Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The dataset contains 7,043 customer records and 21 original columns, covering customer demographics, subscribed services, account information, billing details, and churn status.

The target variable is `Churn`:

- `Yes` – Customer discontinued the service.
- `No` – Customer continued the service.

## Tools & Technologies

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Development Environment:** Jupyter Notebook, Visual Studio Code
- **Version Control:** Git and GitHub

## Project Workflow

### 1. Dataset Understanding

The initial analysis focused on understanding the dataset structure, identifying data types, examining statistical summaries, and exploring the distribution of customer churn.

Key activities:
- Inspected dataset dimensions, column names, and data types.
- Examined numerical and categorical variables.
- Analysed the distribution of churn and non-churn customers.
- Checked for missing values and duplicate records.
- Investigated blank values in `TotalCharges`.

**Initial observations:**

- The dataset contained 7,043 customer records and 21 columns.
- Overall customer churn was **26.54%**.
- Identified 11 blank `TotalCharges` values, all belonging to customers with zero tenure.

### 2. Data Cleaning & Preprocessing

Data cleaning and preprocessing were performed to prepare the dataset for analysis and machine learning.

Key activities:
- Converted `TotalCharges` into a numeric data type.
- Handled missing values.
- Removed the `customerID` column from model features.
- Encoded categorical variables into numerical representations.
- Divided the dataset into training and testing sets using stratified sampling.
- Applied feature scaling to numerical variables.

The resulting dataset was prepared for machine learning without including customer identifiers as predictive features.

### 3. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer behaviour and identify factors associated with churn.

The analysis covered customer demographics, tenure, monthly charges, total charges, contract types, payment methods, internet services, and subscribed additional services.

**Key findings:**

- Overall customer churn rate was **26.54%**.
- Month-to-month contracts had a churn rate of **42.71%**, compared with **11.27%** for one-year contracts and **2.83%** for two-year contracts.
- Customers using electronic check payments had a churn rate of **45.29%**.
- Customers without online security had a churn rate of **41.77%**.
- Customers without tech support had a churn rate of **41.64%**.
- Customers who churned had an average tenure of approximately **18 months**, compared with approximately **38 months** for customers who stayed.
- Customers who churned also had higher average monthly charges than customers who remained.

These observations helped identify customer groups and service characteristics associated with higher churn.

#### EDA Visualisations

The following visualisations highlight important patterns identified during exploratory data analysis.

**1. Customer Churn Distribution**

![Customer Churn Distribution](visualizations/customer_churn_distribution.png)

**2. Customer Tenure vs Churn**

![Customer Tenure vs Churn](visualizations/tenure_vs_churn.png)

**3. Monthly Charges vs Churn**

![Monthly Charges vs Churn](visualizations/monthly_charges_vs_churn.png)

**4. Contract Type vs Churn**

![Contract Type vs Churn](visualizations/contract_vs_churn.png)

**5. Payment Method vs Churn**

![Payment Method vs Churn](visualizations/payment_method_vs_churn.png)

### 4. Feature Engineering

Feature engineering was performed to create additional variables that could capture customer behaviour and improve predictive analysis.

Four new features were created:

**TenureGroup**

Grouped customers based on their tenure into four categories:

- New
- Developing
- Established
- Loyal

**ServiceCount**

Calculated the number of selected subscribed online services, including online security, online backup, device protection, tech support, streaming TV, and streaming movies.

**MonthlyChargeCategory**

Grouped customers according to their monthly charges:

- Low
- Medium
- High

**CustomerProfile**

Created customer profiles based on partner and dependent information:

- Individual
- Partner
- Dependent Household
- Family

The engineered features were evaluated alongside the original features to understand their impact on model performance.

### 5. Machine Learning Models

Three classification algorithms were implemented to predict customer churn:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

To understand the impact of feature engineering, each algorithm was evaluated using two feature sets: the original dataset and the dataset containing the four engineered features.

**Model comparison:**

- Logistic Regression achieved the best overall F1-score with the original feature set (**60.40%**).
- Decision Tree achieved an F1-score of **50.73%** with the original features.
- Random Forest achieved an F1-score of **55.86%** with the original features.

The engineered features did not improve overall model performance in this experiment.

Therefore, the baseline Logistic Regression model was selected for further evaluation because it achieved the highest F1-score among the six initial model experiments.

### 6. Model Evaluation & Optimisation

The selected Logistic Regression model was evaluated using accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.

Classification threshold analysis was performed to understand the trade-off between identifying actual churners and minimising false positives.

A classification threshold of **0.40** was selected based on validation performance.

Hyperparameter tuning was also performed using GridSearchCV to explore different regularisation strengths.

**Final model performance on the test dataset:**

- **Accuracy:** 77.86%
- **Precision:** 57.08%
- **Recall:** 66.84%
- **F1-score:** 61.58%
- **ROC-AUC:** 84.20%

The selected threshold improved churn detection compared with the default 0.50 threshold, increasing recall to 66.84%.

### 7. Customer Risk Segmentation

Customers in the test dataset were segmented into three categories based on their predicted churn probabilities.

**High-Risk Customers**

- Number of customers: **209**
- Predicted churn probability: 60% and above
- Actual churn rate: **71.77%**

**Medium-Risk Customers**

- Number of customers: **334**
- Predicted churn probability: 30% to below 60%
- Actual churn rate: **39.52%**

**Low-Risk Customers**

- Number of customers: **866**
- Predicted churn probability: Below 30%
- Actual churn rate: **10.62%**

The results show a clear relationship between predicted risk categories and actual customer churn.

#### High-Risk Customer Characteristics

Further analysis of high-risk customers revealed the following patterns:

- All high-risk customers had month-to-month contracts.
- 94.74% subscribed to fiber-optic internet.
- 78.47% used electronic check payments.
- 98.09% did not have online security.
- 96.65% did not have tech support.
- Average customer tenure was approximately **8.38 months**.
- Average monthly charges were approximately **$81.59**.

These characteristics provide useful insights into the customer groups that may require immediate retention attention.

### 8. Retention Strategy

Based on the customer risk segmentation results, different retention approaches were proposed for each customer category.

**High-Risk Customers – Immediate Priority**

- Personalised retention calls.
- Targeted discounts and annual contract offers.
- Online security promotions.
- Priority technical support.

**Medium-Risk Customers – Moderate Priority**

- Customer satisfaction surveys.
- Personalised service recommendations.
- Customer engagement campaigns.
- Loyalty benefits.

**Low-Risk Customers – Preventive Priority**

- Loyalty rewards and referral programmes.
- Renewal reminders.
- Customer appreciation campaigns.

These recommendations are proposed business actions based on observed customer patterns. Their effectiveness would need to be tested in practice.

## Key Business Insights

1. Month-to-month customers represent an important churn-risk segment.
2. Customers with shorter tenure showed substantially higher churn.
3. Electronic check users had a higher observed churn rate than customers using automatic payment methods.
4. The absence of online security and tech support was associated with higher churn.
5. High-risk customers had a **71.77% actual churn rate**, compared with **10.62% among low-risk customers**.
6. Customer risk segmentation can help businesses prioritise retention efforts and allocate resources more effectively.

## Source Code

The `src/` directory contains reusable Python scripts developed from the project notebooks.

- **data_preprocessing.py:** Handles missing values, categorical encoding, train-test splitting, and feature scaling.
- **feature_engineering.py:** Creates additional customer features, including tenure groups, service counts, monthly charge categories, and customer profiles.
- **customer_segmentation.py:** Assigns customers to low-, medium-, and high-risk categories based on predicted churn probabilities.

Separate test scripts are included to verify the functionality of the reusable modules.


## Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   │
│   └── processed/
│       ├── engineered_customer_churn.csv
│       ├── customer_risk_segmentation.csv
│       ├── customer_retention_strategy.csv
│       ├── final_business_insights.csv
│       ├── final_model_evaluation.csv
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── models/
│
├── notebooks/
│   ├── 01_Dataset_Inspection.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Exploratory_Data_Analysis.ipynb
│   ├── 04_Feature_Engineering.ipynb
│   └── 05_Machine_Learning_Models.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── customer_segmentation.py
│   ├── test_data_preprocessing.py
│   ├── test_feature_engineering.py
│   └── test_customer_segmentation.py
│
├── visualizations/
│   ├── customer_churn_distribution.png
│   ├── tenure_vs_churn.png
│   ├── monthly_charges_vs_churn.png
│   ├── contract_vs_churn.png
│   └── payment_method_vs_churn.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/rithikapurushothaman/Customer-Churn-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Customer-Churn-Prediction
```

### 3. Create a Virtual Environment

```bash
python3 -m venv .venv
```

### 4. Activate the Environment

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks in numerical order to follow the complete project workflow.

## Limitations & Future Improvements

- Explore additional feature engineering and feature selection techniques.
- Experiment with advanced classification algorithms and hyperparameter optimisation.
- Evaluate probability calibration and alternative risk thresholds.
- Develop a customer-facing churn prediction application.
- Test retention strategies using real campaign and customer outcome data.

## Conclusion

This project demonstrates an end-to-end customer churn analysis workflow, combining data preprocessing, exploratory data analysis, feature engineering, machine learning, model evaluation, customer risk segmentation, and business-oriented retention recommendations.

It highlights how predictive analytics can help subscription-based businesses identify customers at risk of churn and make more informed retention decisions.

---

**Project Category:** Data Analytics | Data Science | Machine Learning

**GitHub Repository:** [Customer Churn Prediction](https://github.com/rithikapurushothaman/Customer-Churn-Prediction)