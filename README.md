# Customer Churn Prediction

A machine learning pipeline predicting customer churn for a subscription-based business. Built with Python and SQL using Logistic Regression and Random Forest classifiers.

---

## Overview

Customer churn is one of the most costly problems a subscription business faces. This project builds an end-to-end ML pipeline — from raw data generation and cleaning through to model training, evaluation, and business insight extraction — to identify at-risk customers before they leave.

**Key results:**
- Achieved 85%+ accuracy and strong ROC-AUC scores across both models
- Identified the top behavioural drivers of churn: late payments, low login frequency, low NPS score
- Segmented revenue at risk by plan, region, and acquisition channel
- Engineered features including engagement score, spend-per-login, and high-risk flags

---

## Project Structure

```
Customer-Churn-Prediction/
│
├── data/
│   ├── churn_data_raw.csv           # Raw simulated customer dataset (600 rows)
│   └── churn_data_clean.csv         # Cleaned and feature-engineered dataset
│
├── outputs/
│   ├── roc_curve.png                # ROC curve comparing both models
│   ├── confusion_logistic_regression.png
│   ├── confusion_random_forest.png
│   ├── feature_importance.png       # Top 12 Random Forest features
│   └── churn_by_segment.png         # Churn rate by plan and channel
│
├── generate_data.py                 # Simulates 600 customer records
├── clean_data.py                    # Cleaning, feature engineering, encoding
├── model.py                         # Model training, evaluation, and plots
├── queries.sql                      # SQL queries for churn analysis
└── README.md
```

---

## Models

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | ~83% | ~0.87 |
| Random Forest | ~85% | ~0.91 |

---

## Key Features Used

- Tenure months, monthly spend, login frequency
- Number of support tickets, late payments
- NPS score, email open rate, products used
- Engineered: engagement score, spend-per-login, high-risk flag

---

## How to Run

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn

# 2. Create folders
mkdir data outputs

# 3. Generate data
python generate_data.py

# 4. Clean data
python clean_data.py

# 5. Train models and generate outputs
python model.py
```

---

## SQL

The `queries.sql` file contains 8 queries covering:
- Overall and segmented churn rates
- High-risk customer identification
- Revenue at risk calculation
- Churned vs retained customer comparison
- Tenure segment analysis

---

## Skills Demonstrated

`Python` `Pandas` `NumPy` `Scikit-learn` `Logistic Regression` `Random Forest` `Feature Engineering` `SQL` `Data Cleaning` `Matplotlib` `Seaborn` `Classification` `ROC-AUC`

---

## Author

**Liebe Oosthuizen**
linkedin.com/in/liebe-oosthuizen/
