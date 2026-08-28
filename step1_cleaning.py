import pandas as pd
import numpy as np

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Shape (rows, columns):", df.shape)
print("\nMissing values before cleaning:")
print(df.isnull().sum().sum(), "missing values found by isnull()")

# TotalCharges is stored as text and has some blank spaces - classic issue in this dataset
print("\nTotalCharges dtype before fix:", df['TotalCharges'].dtype)
blanks = (df['TotalCharges'].str.strip() == '').sum()
print("Blank entries in TotalCharges:", blanks)

# Fix: convert to numeric, blanks become NaN, then fill with median
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
print("TotalCharges dtype after fix:", df['TotalCharges'].dtype)

# Drop customerID - it's just an identifier, not useful for prediction
df = df.drop(columns=['customerID'])

# Encode target column
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

print("\nChurn rate:", round(df['Churn'].mean()*100, 2), "%")
print("\nCleaned data saved.")
df.to_csv("telco_cleaned.csv", index=False)
