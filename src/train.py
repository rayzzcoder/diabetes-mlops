import pandas as pd
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ----------------------------------
# 1. Load SMOTE Training Dataset
# ----------------------------------

train_data = pd.read_csv("data/processed/train_smote.csv")

X_train = train_data.drop("diabetes", axis=1)
y_train = train_data["diabetes"]

print("Training dataset shape:", X_train.shape)

# ----------------------------------
# 2. Create Models
# ----------------------------------

models = {
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "decision_tree": DecisionTreeClassifier(
        random_state=42
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}

# ----------------------------------
# 3. Create Models Directory
# ----------------------------------

os.makedirs("models", exist_ok=True)

# ----------------------------------
# 4. Train and Save Models
# ----------------------------------

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    model_path = f"models/{name}.pkl"

    joblib.dump(model, model_path)

    print(f"{name} trained successfully!")
    print(f"Model saved at: {model_path}")

print("\nAll models trained and saved successfully!")
