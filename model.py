"""
model.py
Trains and evaluates Logistic Regression and Random Forest classifiers
to predict customer churn. Includes feature importance analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics       import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, accuracy_score
)

os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

def load(filepath="data/churn_data_clean.csv"):
    df = pd.read_csv(filepath)
    df = df.drop(columns=["customer_id"], errors="ignore")
    X  = df.drop(columns=["churned"])
    y  = df["churned"]
    return X, y

def split_scale(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler  = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test  = pd.DataFrame(scaler.transform(X_test),      columns=X.columns)
    return X_train, X_test, y_train, y_test

def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]
    acc    = accuracy_score(y_test, y_pred)
    auc    = roc_auc_score(y_test, y_prob)
    print(f"\n=== {name} ===")
    print(f"  Accuracy : {acc:.2%}")
    print(f"  ROC-AUC  : {auc:.3f}")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))
    return y_pred, y_prob, acc, auc

def plot_roc(models_data):
    plt.figure(figsize=(8, 5))
    for name, y_test, y_prob, auc in models_data:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0,1],[0,1],"k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Churn Prediction Models", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png", dpi=150)
    plt.close()
    print("Saved: outputs/roc_curve.png")

def plot_confusion(name, y_test, y_pred):
    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Retained","Churned"],
                yticklabels=["Retained","Churned"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}", fontweight="bold")
    plt.tight_layout()
    fname = f"outputs/confusion_{name.lower().replace(' ','_')}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved: {fname}")

def plot_feature_importance(rf, X):
    fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(9, 5))
    fi.plot(kind="bar", ax=ax, color="#3498db")
    ax.set_title("Top 12 Feature Importances — Random Forest", fontweight="bold")
    ax.set_ylabel("Importance")
    ax.set_xticklabels(fi.index, rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()
    print("Saved: outputs/feature_importance.png")

def plot_churn_by_segment(df_raw):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    churn_plan = df_raw.groupby("plan")["churned"].mean().sort_values(ascending=False)
    churn_plan.plot(kind="bar", ax=axes[0], color="#e74c3c", alpha=0.8)
    axes[0].set_title("Churn Rate by Plan", fontweight="bold")
    axes[0].set_ylabel("Churn Rate")
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axes[0].set_xticklabels(churn_plan.index, rotation=0)

    churn_channel = df_raw.groupby("acquisition_channel")["churned"].mean().sort_values(ascending=False)
    churn_channel.plot(kind="bar", ax=axes[1], color="#9b59b6", alpha=0.8)
    axes[1].set_title("Churn Rate by Acquisition Channel", fontweight="bold")
    axes[1].set_ylabel("Churn Rate")
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axes[1].set_xticklabels(churn_channel.index, rotation=20, ha="right")

    plt.tight_layout()
    plt.savefig("outputs/churn_by_segment.png", dpi=150)
    plt.close()
    print("Saved: outputs/churn_by_segment.png")

if __name__ == "__main__":
    X, y = load()
    X_train, X_test, y_train, y_test = split_scale(X, y)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_pred, lr_prob, lr_acc, lr_auc = evaluate("Logistic Regression", lr, X_test, y_test)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred, rf_prob, rf_acc, rf_auc = evaluate("Random Forest", rf, X_test, y_test)

    # Cross-validation
    cv_scores = cross_val_score(rf, X, y, cv=5, scoring="roc_auc")
    print(f"\nRandom Forest 5-Fold CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Plots
    plot_roc([
        ("Logistic Regression", y_test, lr_prob, lr_auc),
        ("Random Forest",       y_test, rf_prob, rf_auc),
    ])
    plot_confusion("Logistic Regression", y_test, lr_pred)
    plot_confusion("Random Forest",       y_test, rf_pred)
    plot_feature_importance(rf, X)

    df_raw = pd.read_csv("data/churn_data_raw.csv")
    plot_churn_by_segment(df_raw)

    print("\nAll models trained and outputs saved.")
