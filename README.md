# Diabetes Classification — MLOps

A machine learning classification project that predicts diabetes using Scikit-learn. The project demonstrates a complete ML workflow, including data preprocessing, class balancing with SMOTE, model training, evaluation, and dataset/model versioning using DVC.

## 1. Project Overview

This project implements a diabetes classification pipeline using a synthetic dataset containing 5,000 records.

The main objectives are:

- Explore and preprocess the dataset.
- Split the dataset into training and testing sets using stratified sampling.
- Apply Min-Max scaling to numerical features.
- Handle class imbalance using SMOTE on the training data only.
- Train three machine learning classification models.
- Evaluate models using Accuracy, Precision, and Recall.
- Track datasets, trained models, and results using DVC.
- Maintain source code and project documentation using Git.

**Note:** This project uses synthetic data for educational purposes. Its results should not be interpreted as clinical or medical predictions.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning algorithms and preprocessing |
| Imbalanced-learn | SMOTE for class balancing |
| Matplotlib / Seaborn | Data visualization |
| Joblib | Saving and loading trained models |
| Git | Source code version control |
| DVC | Dataset and model versioning |

## 3. Dataset Description

The project uses `synthetic_diabetes.csv`.

- Total records: 5,000
- Total columns: 16
- Features: 15
- Target variable: `diabetes`
- Missing values: None

### Features

The dataset contains the following input features:

- age
- sex
- bmi
- systolic_bp
- diastolic_bp
- fasting_glucose
- hba1c
- fasting_insulin
- total_cholesterol
- hdl
- ldl
- triglycerides
- smoker
- physically_active
- family_history_diabetes

The target variable is `diabetes`.

### Original Class Distribution

| Class | Records | Percentage |
|---|---:|---:|
| 0 | 1,770 | 35.4% |
| 1 | 3,230 | 64.6% |
| **Total** | **5,000** | **100%** |

The dataset initially contains an imbalance between the two target classes.

## 4. Data Preprocessing

Preprocessing is implemented in `src/preprocess.py`.

### Step 1: Train-Test Split

The dataset is divided into:

- 80% training data: 4,000 records
- 20% testing data: 1,000 records

Stratified sampling is used to preserve the original target-class distribution.

`random_state=42` is used for reproducibility.

### Step 2: Min-Max Scaling

Min-Max scaling is applied to the feature columns.

The scaler is fitted using the training data and then applied to the testing data to prevent data leakage.

### Step 3: SMOTE

Synthetic Minority Over-sampling Technique (SMOTE) is applied only to the scaled training data.

This balances the training classes:

| Class | Before SMOTE | After SMOTE |
|---|---:|---:|
| 0 | 1,416 | 2,584 |
| 1 | 2,584 | 2,584 |
| **Total** | **4,000** | **5,168** |

The original testing dataset remains untouched by SMOTE.

### Processed Datasets

The following processed datasets are saved in `data/processed/`:

- `train_original.csv`
- `test_original.csv`
- `train_scaled.csv`
- `test_scaled.csv`
- `train_smote.csv`

These datasets are tracked using DVC.

## 5. Model Training

Model training is implemented in `src/train.py`.

Three Scikit-learn classifiers are trained using the SMOTE-balanced training dataset.

### Models

**1. Logistic Regression**

- Algorithm: Logistic Regression
- Maximum iterations: 1,000
- Random state: 42

**2. Decision Tree**

- Algorithm: Decision Tree Classifier
- Random state: 42

**3. Random Forest**

- Algorithm: Random Forest Classifier
- Number of estimators: 200
- Random state: 42
- Parallel processing: Enabled

### Saved Models and Preprocessing Artifacts

The trained classification models and fitted preprocessing scaler are saved using Joblib.

**Trained Models:**
- `models/logistic_regression.pkl`
- `models/decision_tree.pkl`
- `models/random_forest.pkl`

**Preprocessing Artifact:**
- `models/minmax_scaler.pkl`

The Min-Max scaler is fitted on the original training features and saved during preprocessing. The same fitted scaler can be loaded later to transform new input data before passing it to a trained model.

All model artifacts and the fitted scaler are tracked using DVC. Their corresponding `.dvc` metadata files are maintained in Git.

## 6. Model Evaluation

Model evaluation is implemented in `src/evaluate.py`.

The models are evaluated using the original scaled test dataset, which contains 1,000 records and was not used during training.

The following evaluation metrics are used:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Proportion of positive predictions that are correct.
- **Recall:** Proportion of actual positive cases correctly identified.

### Model Comparison

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Logistic Regression | 0.9600 | 0.9856 | 0.9520 |
| Decision Tree | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 |

The evaluation results are saved in:

`results/model_comparison.csv`

### Evaluation Observations

- Logistic Regression achieved 96% accuracy.
- Decision Tree achieved 100% accuracy.
- Random Forest achieved 100% accuracy.
- Both tree-based models correctly classified all 1,000 test records in this experiment.

The perfect scores should be interpreted cautiously because the dataset is synthetic. They do not establish that these models would achieve equivalent performance on real-world medical data.

## 7. Diagnostic Analysis

Additional diagnostics are implemented in `src/diagnose.py`.

The diagnostic script examines:

- Training and testing accuracy.
- Confusion matrices for all three models.
- Exact feature-row overlap between the original training and testing datasets.
- Correlations between input features and the target variable.

### Diagnostic Findings

The exact feature-row overlap between the original training and testing sets was zero.

The strongest positive feature correlations with the target were:

| Feature | Correlation |
|---|---:|
| HbA1c | 0.7553 |
| Fasting Glucose | 0.7497 |
| Systolic BP | 0.4537 |
| BMI | 0.4501 |

These findings help explain the predictive patterns in the synthetic dataset. Zero exact row overlap does not, by itself, rule out every possible form of data leakage.

## 8. Project Structure

```text
diabetes-mlops/
│
├── data/
│   ├── raw/
│   │   └── synthetic_diabetes.csv.dvc
│   │   
│   │
│   └── processed/
│       ├── train_original.csv.dvc
│       ├── test_original.csv.dvc
│       ├── train_scaled.csv.dvc
│       ├── test_scaled.csv.dvc
│       └── train_smote.csv.dvc
│
├── models/
│   ├── logistic_regression.pkl.dvc
│   ├── decision_tree.pkl.dvc
│   ├── random_forest.pkl.dvc
│   └── minmax_scaler.pkl.dvc
|
├── notebooks/
│   └── diabetes_classification.ipynb
│
├── results/
│   ├── model_comparison.csv.dvc
│   └── diagnosis_report.txt.dvc
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── diagnose.py
│
├── .dvc/
├── .dvcignore
├── .gitignore
├── requirements.txt
└── README.md
```

DVC generates `.dvc` metadata files alongside tracked artifacts. These metadata files are maintained in Git.

## 9. Installation and Setup

### Clone the Repository

```bash
git clone https://github.com/rayzzcoder/diabetes-mlops
cd diabetes-mlops
```

### Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
pip install -r requirements.txt
```

### Install DVC

If DVC is not already included in the requirements:

```powershell
pip install dvc
```

## 10. Running the Project

Run the scripts from the project root directory.

### Step 1: Preprocess the Dataset

```powershell
python src/preprocess.py
```

### Step 2: Train the Models

```powershell
python src/train.py
```

### Step 3: Evaluate the Models

```powershell
python src/evaluate.py
```

### Step 4: Run Diagnostic Analysis

```powershell
python src/diagnose.py
```

## 11. DVC Version Control

DVC is used to track datasets and trained model artifacts without storing the large binary files directly in Git.

The project tracks:

- Raw dataset.
- Five processed dataset versions.
- Three trained model files.
- Evaluation and diagnostic results, where added to DVC.

Typical DVC commands:

```powershell
dvc status
dvc add data/processed/train_smote.csv
dvc add models/random_forest.pkl
```

The generated `.dvc` metadata files are committed to Git.

**Important:** DVC tracking metadata and a local DVC cache do not automatically make artifacts available to other machines. A configured DVC remote and `dvc push` are needed to share the artifact contents independently of the local machine.

## 12. Conclusion

This project demonstrates an end-to-end machine learning workflow using Python and Scikit-learn.

It covers data exploration, preprocessing, class balancing, model training, evaluation, diagnostic analysis, and artifact versioning with DVC.

The experiment shows strong classification performance from the Decision Tree and Random Forest models on the synthetic test dataset, while also demonstrating reproducible preprocessing and model evaluation practices.