import sys
from pathlib import Path
import pandas as pd
import joblib

# Save all printed output to a report file
report_path = Path("results/diagnosis_report.txt")
report_path.parent.mkdir(parents=True, exist_ok=True)

report_file = open(report_path, "w", encoding="utf-8")
original_stdout = sys.stdout
sys.stdout = report_file

from sklearn.metrics import confusion_matrix

# Load training and testing data
train = pd.read_csv("data/processed/train_smote.csv")
test = pd.read_csv("data/processed/test_scaled.csv")

X_train = train.drop("diabetes", axis=1)
y_train = train["diabetes"]

X_test = test.drop("diabetes", axis=1)
y_test = test["diabetes"]

models = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl"
}

for name, path in models.items():

    model = joblib.load(path)

    print(f"\n{'='*40}")
    print(name)
    print(f"{'='*40}")

    print("Training accuracy:", model.score(X_train, y_train))
    print("Testing accuracy:", model.score(X_test, y_test))

    predictions = model.predict(X_test)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# Check for identical feature records across original splits
train_original = pd.read_csv(
    "data/processed/train_original.csv"
)

test_original = pd.read_csv(
    "data/processed/test_original.csv"
)

train_features = train_original.drop("diabetes", axis=1)
test_features = test_original.drop("diabetes", axis=1)

overlap = test_features.merge(
    train_features.drop_duplicates(),
    how="inner"
)

print("\nExact feature overlap between original train and test:")
print(len(overlap))

# Check feature correlations with target
print("\nFeature correlations with diabetes:")
print(
    train_original.corr()["diabetes"]
    .drop("diabetes")
    .sort_values(ascending=False)
)

# Restore terminal output and close report
sys.stdout = original_stdout
report_file.close()

print(f"\nDiagnostic report saved to: {report_path}")