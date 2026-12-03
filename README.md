# Customer-Churn-Prediction
Customer Churn Prediction, Risk Segmentation &amp; Retention Strategy

# Customer Churn Prediction, Risk Segmentation & Retention Strategy

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who are likely to discontinue their services helps businesses take proactive steps to improve customer retention.

This project uses the IBM Telco Customer Churn dataset to explore customer behaviour, identify churn patterns, build machine learning models, segment customers according to churn risk, and develop data-driven retention strategies.

## Business Objectives

- Understand customer characteristics and factors associated with churn.
- Perform data cleaning, exploratory data analysis (EDA), and feature engineering.
- Build and compare machine learning models to predict customer churn.
- Identify high-, medium-, and low-risk customer segments.
- Develop actionable retention strategies based on customer risk profiles.

## Dataset

**Source:** [IBM Telco Customer Churn Dataset – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The dataset contains 7,043 customer records and 21 original columns, covering customer demographics, subscribed services, account information, billing details, and churn status.

**Target variable:** `Churn`

- `Yes` – Customer discontinued the service.
- `No` – Customer continued the service.

## Tools & Technologies

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Development Environment:** Jupyter Notebook, Visual Studio Code
- **Version Control:** Git and GitHub

## Project Workflow

### 1. Dataset Understanding

- Inspected dataset dimensions, data types, and statistical summaries.
- Examined customer churn distribution.
- Analysed categorical and numerical variables.
- Identified 11 blank values in `TotalCharges`, associated with customers having zero tenure.

### 2. Data Cleaning & Preprocessing

- Converted `TotalCharges` into a numeric data type.
- Handled missing values.
- Removed the customer ID column from model features.
- Encoded categorical variables.
- Split the data into training and testing sets using stratified sampling.
- Applied feature scaling to numerical variables.

### 3. Exploratory Data Analysis

Analysed customer demographics, service subscriptions, contracts, billing methods, and financial behaviour.

Key observations:

- Overall customer churn rate was **26.54%**.
- Month-to-month contracts had a churn rate of **42.71%**.
- Two-year contracts had a churn rate of **2.83%**.
- Customers using electronic checks had a churn rate of **45.29%**.
- Customers without online security had a churn rate of **41.77%**.
- Customers who churned had a lower average tenure than customers who stayed.

### 4. Feature Engineering

Created four additional features to capture customer behaviour and service characteristics:

| Engineered Feature | Description |
|---|---|
| TenureGroup | Groups customers by tenure: New, Developing, Established, and Loyal |
| ServiceCount | Counts the number of selected subscribed online services |
| MonthlyChargeCategory | Groups monthly charges into Low, Medium, and High |
| CustomerProfile | Segments customers based on partner