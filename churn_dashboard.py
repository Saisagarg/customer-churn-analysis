import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")
st.title("Customer Churn Prediction Dashboard")

df = pd.read_csv("telco_cleaned.csv")
preds = pd.read_csv("model_predictions.csv")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total customers", len(df))
col2.metric("Churn rate", f"{df['Churn'].mean()*100:.1f}%")
col3.metric("Monthly revenue at risk", f"${df[df['Churn']==1]['MonthlyCharges'].sum():,.0f}")
col4.metric("Model recall", f"{(preds['actual_churn']==preds['predicted_churn'])[preds['actual_churn']==1].mean()*100:.1f}%")

st.subheader("Churn rate by contract type")
churn_by_contract = df.groupby('Contract')['Churn'].mean().reset_index()
churn_by_contract['Churn'] = churn_by_contract['Churn']*100
fig1 = px.bar(churn_by_contract, x='Contract', y='Churn', labels={'Churn':'Churn rate (%)'})
st.plotly_chart(fig1, use_container_width=True)

st.subheader("Churn rate by internet service")
churn_by_net = df.groupby('InternetService')['Churn'].mean().reset_index()
churn_by_net['Churn'] = churn_by_net['Churn']*100
fig2 = px.bar(churn_by_net, x='InternetService', y='Churn', labels={'Churn':'Churn rate (%)'})
st.plotly_chart(fig2, use_container_width=True)

st.subheader("High-risk customers (from model predictions)")
high_risk = preds[preds['churn_probability'] > 0.5].sort_values('churn_probability', ascending=False)
st.dataframe(high_risk[['churn_probability','actual_churn','predicted_churn']].head(20))
