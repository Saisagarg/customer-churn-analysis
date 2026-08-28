import pandas as pd

df = pd.read_csv("telco_cleaned.csv")

print("=== Churn rate by Contract type ===")
print((df.groupby('Contract')['Churn'].mean()*100).round(2))

print("\n=== Churn rate by Internet Service ===")
print((df.groupby('InternetService')['Churn'].mean()*100).round(2))

print("\n=== Churn rate by Payment Method ===")
print((df.groupby('PaymentMethod')['Churn'].mean()*100).round(2))

print("\n=== Average tenure: churned vs stayed ===")
print(df.groupby('Churn')['tenure'].mean().round(1))

print("\n=== Average Monthly Charges: churned vs stayed ===")
print(df.groupby('Churn')['MonthlyCharges'].mean().round(2))

print("\n=== Correlation with Churn (numeric columns) ===")
print(df[['tenure','MonthlyCharges','TotalCharges','Churn']].corr()['Churn'].round(3))
