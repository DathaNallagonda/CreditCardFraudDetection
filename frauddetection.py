# Requirements: install packages from requirements.txt or with pip:
# pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Step 5: If ZIP File → Extract Then Load
"""
import zipfile

with zipfile.ZipFile("dataset.zip", 'r') as zip_ref:   # Change zip name
    zip_ref.extractall()

df = pd.read_csv("creditcard.csv")   # Change CSV name if needed
"""

# =====================
# Helper functions
# =====================

def risk_level(score):
    if score < 30:
        return "Low Risk"
    elif score < 70:
        return "Medium Risk"
    else:
        return "High Risk"


def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path)
    print(df.head())
    print(df.shape)
    print(df.info())
    print(df['Class'].value_counts())

    X = df.drop('Class', axis=1)
    y = df['Class']
    return X, y


def main(csv_path: str):
    X, y = load_and_prepare(csv_path)
    # to scale amount and time
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X[['Amount', 'Time']] = scaler.fit_transform(X[['Amount', 'Time']])

    # To train test split
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # to handle imbalance
    from imblearn.over_sampling import SMOTE

    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    print(y_train_sm.value_counts())

    # Logistic Regression
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_sm, y_train_sm)

    # Prediction (Logistic)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluation
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

    print("Logistic Regression Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print("Logistic ROC AUC:", roc_auc_score(y_test, y_prob))

    # Convert probability to percentage risk score
    risk_score = y_prob * 100
    risk_category = [risk_level(i) for i in risk_score]

    results = pd.DataFrame({
        "Actual_Class": y_test.values,
        "Fraud_Probability": y_prob,
        "Risk_Score_%": risk_score,
        "Risk_Level": risk_category,
    })

    print(results.head())

    # Random Forest Model
    from sklearn.ensemble import RandomForestClassifier

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_sm, y_train_sm)

    rf_pred = rf_model.predict(X_test)
    rf_prob = rf_model.predict_proba(X_test)[:, 1]

    print("Random Forest Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
    print(classification_report(y_test, rf_pred))
    print("Random Forest ROC AUC:", roc_auc_score(y_test, rf_prob))

    # Save Random Forest model
    import pickle

    with open("fraud_rf_model.pkl", "wb") as f:
        pickle.dump(rf_model, f)

    # Load model demonstration
    with open("fraud_rf_model.pkl", "rb") as f:
        loaded_model = pickle.load(f)
    new_prob = loaded_model.predict_proba(X_test)[:, 1]

    new_risk_score = new_prob * 100

    rf_risk_score = rf_prob * 100
    rf_risk_category = [risk_level(i) for i in rf_risk_score]

    rf_results = pd.DataFrame({
        "Actual_Class": y_test.values,
        "RF_Fraud_Probability": rf_prob,
        "RF_Risk_Score_%": rf_risk_score,
        "RF_Risk_Level": rf_risk_category,
    })

    print(rf_results.head(10))

    # Plots and metrics comparison
    import numpy as np
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    from sklearn.metrics import precision_score, recall_score, f1_score
    from sklearn.metrics import roc_curve

    cm_rf = confusion_matrix(y_test, rf_pred)
    disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf)
    disp_rf.plot()
    plt.title("Random Forest Confusion Matrix")
    plt.show()

    log_precision = precision_score(y_test, y_pred)
    log_recall = recall_score(y_test, y_pred)
    log_f1 = f1_score(y_test, y_pred)

    rf_precision = precision_score(y_test, rf_pred)
    rf_recall = recall_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred)

    metrics_names = ["Precision", "Recall", "F1 Score"]
    log_values = [log_precision, log_recall, log_f1]
    rf_values = [rf_precision, rf_recall, rf_f1]

    x = np.arange(len(metrics_names))

    plt.figure()
    plt.bar(x - 0.2, log_values, width=0.4, label="Logistic Regression")
    plt.bar(x + 0.2, rf_values, width=0.4, label="Random Forest")
    plt.xticks(x, metrics_names)
    plt.ylabel("Score")
    plt.title("Model Metrics Comparison")
    plt.legend()
    plt.show()

    log_fpr, log_tpr, _ = roc_curve(y_test, y_prob)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

    plt.figure()
    plt.plot(log_fpr, log_tpr, label="Logistic Regression")
    plt.plot(rf_fpr, rf_tpr, label="Random Forest")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.show()

    importances = rf_model.feature_importances_
    features = X.columns

    feat_imp = pd.Series(importances, index=features).sort_values(ascending=False)

    plt.figure()
    feat_imp.head(10).plot(kind="bar")
    plt.title("Top 10 Important Features - Random Forest")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud detection training script")
    parser.add_argument(
        "--csv",
        dest="csv",
        default="creditcard.csv",
        help="Path to the credit card transactions CSV file",
    )
    args = parser.parse_args()
    main(args.csv)

