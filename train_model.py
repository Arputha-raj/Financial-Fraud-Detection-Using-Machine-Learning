
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve)
from sklearn.model_selection import FixedThresholdClassifier, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_FILE = "AIML Dataset.csv"  # change to your file name
SAMPLE_FRAC = 0.2               # use 1.0 for the full data (slower)
USE_BALANCES = True             # also try False and compare
SEED = 42

df = pd.read_csv(DATA_FILE)
if SAMPLE_FRAC < 1:
    # Sample each class equally so the fraud rate stays the same
    df = df.groupby("isFraud").sample(frac=SAMPLE_FRAC, random_state=SEED)

numeric = ["amount"]
if USE_BALANCES:
    numeric += ["oldbalanceOrg", "newbalanceOrig",
                "oldbalanceDest", "newbalanceDest"]
categorical = ["type"]

X = df[categorical + numeric]
y = df["isFraud"]

# 60% train, 20% validation (choose model and threshold), 20% test (final score)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=SEED)

neg_pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=15, class_weight="balanced",
        n_jobs=-1, random_state=SEED),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        scale_pos_weight=neg_pos_ratio, eval_metric="aucpr",
        n_jobs=-1, random_state=SEED),
}

fitted, scores = {}, {}
for name, model in models.items():
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    pipe = Pipeline([("prep", prep), ("clf", model)]).fit(X_train, y_train)
    fitted[name] = pipe
    scores[name] = average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1])
    print(f"{name}: validation PR-AUC = {scores[name]:.4f}")

best_name = max(scores, key=scores.get)
best = fitted[best_name]

# Pick the probability cut-off with the highest F1 on validation data
precision, recall, thresholds = precision_recall_curve(
    y_val, best.predict_proba(X_val)[:, 1])
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
threshold = float(thresholds[np.argmax(f1[:-1])])

final = FixedThresholdClassifier(
    best, threshold=threshold, response_method="predict_proba")
# Fit on the training data only, matching how the threshold was chosen
final.fit(X_train, y_train)

pred = final.predict(X_test)
print(f"\nBest model: {best_name}, threshold = {threshold:.3f}")
print(classification_report(y_test, pred, digits=4))
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_test, pred))

joblib.dump(final, "fraud_detection_pipeline.pkl")
print("\nSaved fraud_detection_pipeline.pkl")