import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

df = pd.read_csv("telco_features.csv")

X = df.drop(columns=['Churn'])
y = df['Churn']

# bool columns from get_dummies need to become int
X = X.astype({col: 'int' for col in X.select_dtypes('bool').columns})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale numeric features for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("=== Baseline: Logistic Regression ===")
log_model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
log_model.fit(X_train_scaled, y_train)
log_preds = log_model.predict(X_test_scaled)
log_proba = log_model.predict_proba(X_test_scaled)[:,1]

print("Accuracy: ", round(accuracy_score(y_test, log_preds),4))
print("Precision:", round(precision_score(y_test, log_preds),4))
print("Recall:   ", round(recall_score(y_test, log_preds),4))
print("F1:       ", round(f1_score(y_test, log_preds),4))
print("ROC-AUC:  ", round(roc_auc_score(y_test, log_proba),4))

print("\n=== Final model: XGBoost ===")
scale_pos_weight = (y_train==0).sum() / (y_train==1).sum()  # handle imbalance
xgb_model = XGBClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    scale_pos_weight=scale_pos_weight, eval_metric='logloss', random_state=42
)
xgb_model.fit(X_train, y_train)
xgb_preds = xgb_model.predict(X_test)
xgb_proba = xgb_model.predict_proba(X_test)[:,1]

print("Accuracy: ", round(accuracy_score(y_test, xgb_preds),4))
print("Precision:", round(precision_score(y_test, xgb_preds),4))
print("Recall:   ", round(recall_score(y_test, xgb_preds),4))
print("F1:       ", round(f1_score(y_test, xgb_preds),4))
print("ROC-AUC:  ", round(roc_auc_score(y_test, xgb_proba),4))

print("\nConfusion matrix (XGBoost):")
cm = confusion_matrix(y_test, xgb_preds)
print("               Predicted: No   Predicted: Yes")
print(f"Actual: No       {cm[0][0]:<12} {cm[0][1]}")
print(f"Actual: Yes      {cm[1][0]:<12} {cm[1][1]}")

print("\n=== Top 8 features driving churn (XGBoost feature importance) ===")
importances = pd.Series(xgb_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importances.head(8).round(4))

# Save model results for the dashboard
X_test_out = X_test.copy()
X_test_out['actual_churn'] = y_test.values
X_test_out['predicted_churn'] = xgb_preds
X_test_out['churn_probability'] = xgb_proba.round(4)
X_test_out.to_csv("model_predictions.csv", index=False)
print("\nPredictions saved to model_predictions.csv for the dashboard.")
