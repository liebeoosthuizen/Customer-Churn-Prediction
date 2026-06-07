"""
clean_data.py
Cleans raw churn data — handles missing values, encodes categoricals,
engineers features, and prepares dataset for modelling.
"""

import pandas as pd
import numpy as np

def load(filepath="data/churn_data_raw.csv"):
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns.")
    return df

def clean(df):
    print("\n--- Cleaning ---")

    # Drop duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows.")

    # Fill any nulls
    df["nps_score"]      = df["nps_score"].fillna(df["nps_score"].median())
    df["email_open_rate"]= df["email_open_rate"].fillna(df["email_open_rate"].mean())

    # Feature engineering
    df["spend_per_login"]    = (df["monthly_spend"] / (df["num_logins_30d"] + 1)).round(2)
    df["tickets_per_month"]  = (df["num_support_tickets"] / (df["tenure_months"] + 1)).round(4)
    df["engagement_score"]   = (
        df["num_logins_30d"] * 0.4
        + df["num_products_used"] * 0.3
        + df["email_open_rate"] * 10 * 0.3
    ).round(2)
    df["high_risk"]          = (
        (df["late_payments"] >= 2) |
        (df["num_logins_30d"] < 5) |
        (df["nps_score"] <= 3)
    ).astype(int)

    # Encode categoricals
    df = pd.get_dummies(df, columns=["plan", "region", "acquisition_channel", "support_tier"], drop_first=True)

    print(f"Final shape: {df.shape}")
    return df

def save(df, filepath="data/churn_data_clean.csv"):
    df.to_csv(filepath, index=False)
    print(f"Saved to {filepath}.")

if __name__ == "__main__":
    df = load()
    df = clean(df)
    print(df.head())
    save(df)
