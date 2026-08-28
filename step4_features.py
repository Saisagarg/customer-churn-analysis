import pandas as pd
import numpy as np

df = pd.read_csv("telco_cleaned.csv")

# Feature 1: tenure buckets (based on what EDA showed us matters)
def tenure_group(t):
    if t <= 12: return "0-1yr"
    elif t <= 24: return "1-2yr"
    elif t <= 48: return "2-4yr"
    else: return "4yr+"
df['tenure_group'] = df['tenure'].apply(tenure_group)

# Feature 2: total number of add-on services subscribed (engagement signal)
service_cols = ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
df['num_services'] = (df[service_cols] == 'Yes').sum(axis=1)

# Feature 3: flag for the highest-risk combo we found in SQL
df['high_risk_combo'] = ((df['Contract']=='Month-to-month') & (df['PaymentMethod']=='Electronic check')).astype(int)

print("New columns added: tenure_group, num_services, high_risk_combo")
print("\nSample:")
print(df[['tenure','tenure_group','num_services','high_risk_combo','Churn']].head())

# One-hot encode all categorical columns
categorical_cols = df.select_dtypes(include='object').columns.tolist()
print("\nCategorical columns being one-hot encoded:", categorical_cols)

df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
print("\nShape after encoding:", df_encoded.shape)

df_encoded.to_csv("telco_features.csv", index=False)
print("Feature-engineered data saved.")
