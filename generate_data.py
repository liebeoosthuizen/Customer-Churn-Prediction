"""
generate_data.py
Generates simulated customer churn dataset for a subscription-based business.
600 customers with behavioural, demographic, and usage features.
"""

import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

N = 600

plans        = ["Basic", "Standard", "Premium"]
regions      = ["Northeast", "Southeast", "Midwest", "Southwest", "West"]
channels     = ["Organic", "Paid Search", "Social Media", "Referral", "Email"]
support_tier = ["Bronze", "Silver", "Gold"]

data = {
    "customer_id":         [f"CUST{str(i).zfill(4)}" for i in range(1, N+1)],
    "age":                 np.random.randint(18, 65, N),
    "region":              np.random.choice(regions, N),
    "acquisition_channel": np.random.choice(channels, N),
    "plan":                np.random.choice(plans, N, p=[0.4, 0.35, 0.25]),
    "support_tier":        np.random.choice(support_tier, N, p=[0.5, 0.35, 0.15]),
    "tenure_months":       np.random.randint(1, 60, N),
    "monthly_spend":       np.round(np.random.uniform(20, 200, N), 2),
    "num_logins_30d":      np.random.randint(0, 60, N),
    "num_support_tickets": np.random.randint(0, 10, N),
    "num_products_used":   np.random.randint(1, 8, N),
    "email_open_rate":     np.round(np.random.beta(2, 5, N), 3),
    "late_payments":       np.random.randint(0, 5, N),
    "discount_used":       np.random.choice([0, 1], N, p=[0.6, 0.4]),
    "nps_score":           np.random.randint(0, 11, N),
}

df = pd.DataFrame(data)

churn_prob = (
    0.30
    - 0.004 * df["tenure_months"]
    - 0.003 * df["num_logins_30d"]
    - 0.015 * df["nps_score"]
    + 0.040 * df["num_support_tickets"]
    + 0.050 * df["late_payments"]
    - 0.020 * df["num_products_used"]
    + 0.002 * (df["plan"] == "Basic").astype(int)
).clip(0.05, 0.95)

df["churned"] = np.random.binomial(1, churn_prob)

df.to_csv("data/churn_data_raw.csv", index=False)
print(f"Generated {len(df)} rows. Churn rate: {df['churned'].mean():.1%}")
print(df.head())
