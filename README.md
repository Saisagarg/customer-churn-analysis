# Customer Churn Prediction & Business Intelligence Platform

An end-to-end analytics engagement simulating a telecom client scenario: identifying which customers are at risk of leaving, quantifying the revenue impact, and recommending where the retention budget should go.

---

## Executive summary

**The problem.** The client is losing roughly a quarter of its customer base every year. Acquiring a new customer costs significantly more than retaining an existing one, so the business needs to know *which* customers are about to leave, and *why*, in time to act.

**What we found.** Churn is not random — it is concentrated in a small number of identifiable segments:

- Customers on **month-to-month contracts** churn at **42.7%**, versus 2.8% for two-year contracts.
- Customers paying by **electronic check** churn at **45.3%**, the highest of any payment method.
- Customers on **month-to-month contracts paying by electronic check** — the single riskiest segment — churn at **53.7%**.
- **Fiber optic** internet customers churn at **41.9%**, nearly double the DSL rate, despite paying more per month.
- Risk is heavily front-loaded: customers in their first 12 months churn at **48.3%**, compared to a 26.5% churn rate across the base as a whole.

**What we recommend.** Rather than a blanket retention campaign, we recommend targeting a defined high-risk segment — flagged by the model below — with a modest retention offer. Under conservative assumptions, this targeted approach is estimated to generate a net benefit of roughly **$167,600 per year** (detail below). We recommend piloting this on the highest-risk segment first (month-to-month + electronic check customers in their first year) before rolling out further.

**Caveats.** This is a model, not a certainty — see [Limitations](#limitations-and-caveats) before acting on it.

---

## Business impact estimate

Using the model's output on a held-out test set, scaled to the full customer base of 7,043 customers:

| Metric | Estimate |
|---|---|
| Customers flagged as high-risk | ~2,899 |
| Assumed retention offer | $10/month discount per flagged customer |
| Assumed offer success rate | 20% (conservative — i.e. 1 in 5 offered customers stays because of it) |
| Monthly cost of offers | ~$28,992 |
| Customers retained | ~580 |
| Monthly revenue saved | ~$42,957 |
| **Net monthly benefit** | **~$13,965** |
| **Net annual benefit** | **~$167,577** |

These figures are illustrative, built on assumed offer cost and success rate rather than an A/B test. The actual offer economics (cost per customer, real acceptance rate) would need to be validated with the client before committing budget — but the model gives a defensible starting point for sizing a pilot, and a ranked list of exactly which customers to target first.

---

## Project pipeline

```
Raw customer data (7,043 rows)
        |
Data cleaning (missing values, type fixes)
        |
   -----------------
   |               |
  EDA          SQL analysis
   -----------------
        |
Feature engineering (tenure buckets, service count, risk-combo flag)
        |
   -----------------
   |               |
Logistic Reg.    XGBoost
   -----------------
        |
Model evaluation (Precision, Recall, F1, ROC-AUC)
        |
BI dashboard (Streamlit)
```

## Tech stack

| Layer | Tools |
|---|---|
| Data handling | Python, Pandas, NumPy |
| Analysis | SQL (SQLite), Matplotlib, Seaborn |
| Modeling | Scikit-learn, XGBoost |
| Dashboard | Streamlit |

## Dataset

IBM Telco Customer Churn dataset — 7,043 customers, 21 original features (demographics, account details, services subscribed, billing, and churn status). Publicly available and commonly used as a churn-modeling benchmark; used here as a stand-in for a client's live customer base.

## Key findings (EDA + SQL)

| Finding | Value |
|---|---|
| Overall churn rate | 26.54% |
| Month-to-month contract churn | 42.71% |
| Two-year contract churn | 2.83% |
| Electronic check payment churn | 45.29% |
| Fiber optic churn | 41.89% |
| Highest-risk segment (month-to-month + electronic check) | 53.73% |
| New customers (tenure < 12 months) churn | 48.28% |
| Monthly revenue at risk (current churners) | ~$139,131 |

## Model performance

Baseline (Logistic Regression) vs. final model (XGBoost), evaluated on a 20% held-out test set with class imbalance handled via class weighting:

| Metric | Logistic Regression | XGBoost |
|---|---|---|
| Accuracy | 73.5% | 74.5% |
| Precision | 50.1% | 51.2% |
| Recall | 79.7% | 79.4% |
| F1-score | 0.615 | 0.623 |
| ROC-AUC | 0.842 | 0.841 |

Accuracy alone is not the right metric here — with only ~26.5% of customers churning, a model that predicts "no churn" for everyone would still score ~74% accuracy while being useless. Recall was prioritized during tuning, since missing an actual churner (a false negative) costs the business more than a false alarm: a false alarm means one unnecessary retention offer, while a missed churner means lost revenue with no chance to intervene.

**Top drivers of churn (XGBoost feature importance):**
1. Month-to-month contract + electronic check payment (the highest-risk combination identified in SQL analysis)
2. Contract length (two-year and one-year contracts are strongly protective)
3. Internet service type (fiber optic customers at higher risk)
4. Tenure
5. Online security subscription

## Limitations and caveats

- **Single point-in-time snapshot.** The dataset captures each customer's status at one moment; it doesn't capture how usage or billing changed over time, which would likely improve prediction quality.
- **No macroeconomic or competitive context.** The model doesn't account for external factors — competitor pricing changes, economic conditions, or regional market shifts — that could also be driving churn.
- **Offer economics are assumed, not tested.** The business impact estimate uses an assumed $10/month offer and a 20% success rate; both should be validated with a small A/B test before scaling.
- **Public benchmark dataset.** This uses IBM's public Telco churn dataset rather than live client data. It's used here to demonstrate the analytical approach and pipeline; a real engagement would re-run this process on the client's actual data, which would likely surface a different mix of churn drivers.
- **Model recall (~79%) is not perfect.** Roughly 1 in 5 actual churners would still be missed by this model; it should support human decision-making, not replace it.

## Repository structure

```
├── step1_cleaning.py          # Data cleaning
├── step2_eda.py                # Exploratory data analysis
├── step3_sql.py                 # SQL-based segment analysis
├── step4_features.py         # Feature engineering
├── step5_model.py              # Model training and evaluation
├── step6_business_impact.py  # Business impact estimate
├── churn_dashboard.py       # Streamlit BI dashboard
├── telco_churn.csv               # Raw dataset
└── README.md
```

## How to run

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn streamlit

python step1_cleaning.py
python step2_eda.py
python step3_sql.py
python step4_features.py
python step5_model.py
python step6_business_impact.py

streamlit run churn_dashboard.py
```
