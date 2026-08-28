import pandas as pd

preds = pd.read_csv("model_predictions.csv")

# Flagged high-risk customers = model predicted churn = 1
flagged = preds[preds['predicted_churn'] == 1]
n_flagged = len(flagged)
monthly_revenue_flagged = flagged['MonthlyCharges'].sum()

print("Customers flagged as high-risk (test set):", n_flagged)
print("Their combined monthly revenue: $", round(monthly_revenue_flagged, 2))

# Assumptions for a simple business case
retention_offer_cost_per_customer = 10  # e.g. $10/month discount offered to each flagged customer
success_rate = 0.20  # 20% of offered customers actually stay because of the offer
avg_monthly_charge = flagged['MonthlyCharges'].mean()

total_offer_cost = n_flagged * retention_offer_cost_per_customer
customers_retained = round(n_flagged * success_rate)
revenue_saved = customers_retained * avg_monthly_charge

print("\n--- Business case (test set, ~20% of full customer base) ---")
print(f"Avg monthly charge of flagged customers: ${avg_monthly_charge:.2f}")
print(f"Total monthly cost of retention offers: ${total_offer_cost:,.2f}")
print(f"Customers retained at {int(success_rate*100)}% success rate: {customers_retained}")
print(f"Monthly revenue saved: ${revenue_saved:,.2f}")
print(f"Net monthly benefit: ${revenue_saved - total_offer_cost:,.2f}")

# Scale to full customer base (test set is 20% of 7043 = ~1409)
scale_factor = 7043 / len(preds)
print(f"\n--- Scaled to full customer base ({7043} customers) ---")
print(f"Estimated customers flagged: {round(n_flagged*scale_factor)}")
print(f"Estimated total monthly offer cost: ${total_offer_cost*scale_factor:,.2f}")
print(f"Estimated customers retained: {round(customers_retained*scale_factor)}")
print(f"Estimated monthly revenue saved: ${revenue_saved*scale_factor:,.2f}")
print(f"Estimated net monthly benefit: ${(revenue_saved-total_offer_cost)*scale_factor:,.2f}")
print(f"Estimated ANNUAL net benefit: ${(revenue_saved-total_offer_cost)*scale_factor*12:,.2f}")
