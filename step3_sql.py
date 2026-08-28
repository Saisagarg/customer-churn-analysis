import pandas as pd
import sqlite3

df = pd.read_csv("telco_cleaned.csv")

# Load the dataframe into a real SQL database (in-memory)
conn = sqlite3.connect(":memory:")
df.to_sql("customers", conn, index=False, if_exists="replace")

print("=== Query 1: Churn rate by Contract type (SQL) ===")
q1 = """
SELECT Contract,
       COUNT(*) AS total_customers,
       SUM(Churn) AS churned,
       ROUND(100.0 * SUM(Churn) / COUNT(*), 2) AS churn_rate_pct
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;
"""
print(pd.read_sql(q1, conn))

print("\n=== Query 2: Revenue at risk (total monthly charges of likely churners) ===")
q2 = """
SELECT ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue_at_risk
FROM customers
WHERE Churn = 1;
"""
print(pd.read_sql(q2, conn))

print("\n=== Query 3: High-risk combo - Month-to-month + Electronic check ===")
q3 = """
SELECT COUNT(*) AS total,
       SUM(Churn) AS churned,
       ROUND(100.0 * SUM(Churn) / COUNT(*), 2) AS churn_rate_pct
FROM customers
WHERE Contract = 'Month-to-month' AND PaymentMethod = 'Electronic check';
"""
print(pd.read_sql(q3, conn))

print("\n=== Query 4: New customers (tenure < 12 months) churn rate ===")
q4 = """
SELECT COUNT(*) AS total,
       SUM(Churn) AS churned,
       ROUND(100.0 * SUM(Churn) / COUNT(*), 2) AS churn_rate_pct
FROM customers
WHERE tenure < 12;
"""
print(pd.read_sql(q4, conn))
