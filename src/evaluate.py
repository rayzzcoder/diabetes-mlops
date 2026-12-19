
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score
)

# ----------------------------------
# 1. Load Original Test Dataset
# ----------------------------------

test_data = pd.read_csv("data/processed/test_scaled.csv")

X_test = test_data.drop("diabetes", axis=1)
y_test = test_data["diabetes"]

print("Test dataset shape:", X_test.shape)

# ----------------------------------
# 2. Load Trained Models
# ----------------------------------

model_paths = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl"
}

results = []

# ----------------------------------
# 3. Evaluate Each Model
# ----------------------------------

for model_name, model_path in model_paths.items():

    model = joblib.load(model_path)

    # Generate predictions
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # Store results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall
    })

    print(f"\n{model_name}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

# ----------------------------------
# 4. Create Comparison Table
# ----------------------------------

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# ----------------------------------
# 5. Save Results
# ----------------------------------

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nResults saved to results/model_comparison.csv")
