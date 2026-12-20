import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

# ----------------------------------
# 1. Load Original Dataset
# ----------------------------------

df = pd.read_csv("data/raw/synthetic_diabetes.csv")

X = df.drop("diabetes", axis=1)
y = df["diabetes"]

# ----------------------------------
# 2. Stratified Train-Test Split
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# ----------------------------------
# 3. Save Original Splits
# ----------------------------------

train_original = X_train.copy()
train_original["diabetes"] = y_train

test_original = X_test.copy()
test_original["diabetes"] = y_test

train_original.to_csv(
    "data/processed/train_original.csv", index=False
)

test_original.to_csv(
    "data/processed/test_original.csv", index=False
)

# ----------------------------------
# 4. Min-Max Scaling
# ----------------------------------

scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save fitted scaler for deployment
joblib.dump(scaler, "models/minmax_scaler.pkl")

print("Fitted scaler saved successfully!")

# Convert scaled arrays back to DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X.columns,
    index=X_train.index
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X.columns,
    index=X_test.index
)

# ----------------------------------
# 5. Save Scaled Datasets
# ----------------------------------

train_scaled = X_train_scaled.copy()
train_scaled["diabetes"] = y_train

test_scaled = X_test_scaled.copy()
test_scaled["diabetes"] = y_test

train_scaled.to_csv(
    "data/processed/train_scaled.csv", index=False
)

test_scaled.to_csv(
    "data/processed/test_scaled.csv", index=False
)

# ----------------------------------
# 6. Apply SMOTE to Training Data
# ----------------------------------

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled,
    y_train
)

train_smote = pd.DataFrame(
    X_train_smote,
    columns=X.columns
)

train_smote["diabetes"] = y_train_smote

train_smote.to_csv(
    "data/processed/train_smote.csv", index=False
)

# ----------------------------------
# 7. Verify Results
# ----------------------------------

print("\nOriginal training distribution:")
print(y_train.value_counts())

print("\nSMOTE training distribution:")
print(y_train_smote.value_counts())

print("\nFinal dataset shapes:")
print("Train original:", train_original.shape)
print("Test original:", test_original.shape)
print("Train scaled:", train_scaled.shape)
print("Test scaled:", test_scaled.shape)
print("Train SMOTE:", train_smote.shape)

print("\nPreprocessing completed successfully!")