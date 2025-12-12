# src/train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# Load data
df = pd.read_csv("diabetes.csv")

# Replace impossible zeros
cols_with_zero = ['Glucose', 'Insulin', 'BMI', 'SkinThickness', 'BloodPressure']
for col in cols_with_zero:
    df[col] = df[col].replace(0, df[col].median())

# Features/target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Pipeline
rf = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(random_state=42)
)

param_grid = {
    "randomforestclassifier__n_estimators": [50, 100],
    "randomforestclassifier__max_depth": [None, 6]
}

gs = GridSearchCV(rf, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
gs.fit(X_train, y_train)

best = gs.best_estimator_

print("Test AUC:", roc_auc_score(y_test, best.predict_proba(X_test)[:, 1]))
print(classification_report(y_test, best.predict(X_test)))

# Save final model
joblib.dump(best, "diabetes_model.pkl")
print("Model saved as diabetes_model.pkl")
