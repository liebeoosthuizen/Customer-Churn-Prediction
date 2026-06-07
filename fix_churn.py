# Fix churn rate - adjust logistic coefficients to get ~30% churn
import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)
N = 1000

customer_ids = [f"CUST-{str(i).zfill(5)}" for i in range(1, N + 1)]
age              = np.random.randint(18, 70, N)
tenure_months    = np.random.randint(1, 72, N)
monthly_spend    = np.round(np.random.uniform(10, 300, N), 2)
num_products     = np.random.randint(1, 6, N)
support_calls    = np.random.poisson(2, N)
login_frequency  = np.random.randint(0, 30, N)
contract_type    = np.random.choice(["Month-to-Month", "One Year", "Two Year"], N, p=[0.5, 0.3, 0.2])
payment_method   = np.random.choice(["Credit Card", "Bank Transfer", "PayPal", "Auto-Pay"], N)
region           = np.random.choice(["Northeast", "Southeast", "Midwest", "Southwest", "West"], N)
satisfaction     = np.random.randint(1, 11, N)
email_open_rate  = np.round(np.random.beta(2, 5, N), 3)
late_payments    = np.random.poisson(0.5, N)

churn_score = (
    0.5
    - 0.02 * tenure_months
    - 0.001 * monthly_spend
    + 0.15  * support_calls
    - 0.04  * login_frequency
    - 0.12  * satisfaction
    + 0.25  * late_payments
    - 0.4   * (np.array(contract_type) == "Two Year").astype(int)
    - 0.2   * (np.array(contract_type) == "One Year").astype(int)
    + np.random.normal(0, 0.5, N)
)

churn_prob = 1 / (1 + np.exp(-churn_score))
churned    = (churn_prob > 0.5).astype(int)

df = pd.DataFrame({
    "customer_id": customer_ids,
    "age": age, "tenure_months": tenure_months,
    "monthly_spend": monthly_spend, "num_products": num_products,
    "support_calls": support_calls, "login_frequency": login_frequency,
    "contract_type": contract_type, "payment_method": payment_method,
    "region": region, "satisfaction": satisfaction,
    "email_open_rate": email_open_rate, "late_payments": late_payments,
    "churned": churned
})

print(f"Churn rate: {churned.mean()*100:.1f}% | Churned: {churned.sum()}")
df.to_csv("data/churn_data_raw.csv", index=False)
