
# ==========================================================
# HEART DISEASE PREDICTION USING MACHINE LEARNING
# Dataset: heart.csv
# Algorithms: SVM, Random Forest, KNN
# ==========================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

warnings.filterwarnings("ignore")

# ==========================================================
# 1. LOAD DATASET
# ==========================================================

DATA_PATH = "heart.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

print("\nFirst five records:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

# ==========================================================
# 2. REMOVE DUPLICATE RECORDS
# ==========================================================

print("\n========== DATA CLEANING ==========")

print("Records before cleaning:", len(df))

df = df.drop_duplicates().copy()

print("Records after removing duplicates:", len(df))

# ==========================================================
# 3. TARGET AND FEATURES
# ==========================================================

target_column = "target"

if target_column not in df.columns:
    raise ValueError("Target column 'target' not found.")

# Separate input and output
X = df.drop(columns=[target_column])
y = df[target_column]

# Check target values
if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

print("\nTarget distribution:")
print(y.value_counts())

# ==========================================================
# 4. EXPLORATORY DATA ANALYSIS
# ==========================================================

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# Heart disease distribution
plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="target")

plt.title("Heart Disease Distribution")
plt.xlabel("0 = No Disease, 1 = Disease")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/target_distribution.png")
plt.show()

# Correlation heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png")
plt.show()

# ==========================================================
# 5. FEATURE SELECTION AND PREPROCESSING
# ==========================================================

# Continuous numerical features
numeric_features = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

# Categorical features stored as numerical codes
categorical_features = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal"
]

# Check dataset columns
required_columns = numeric_features + categorical_features

if not all(col in X.columns for col in required_columns):
    raise ValueError("One or more expected features are missing.")

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ==========================================================
# 6. SPLIT DATASET
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================================
# 7. INITIALIZE MACHINE LEARNING ALGORITHMS
# ==========================================================

models = {

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        probability=True,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    )
}

# ==========================================================
# 8. MODEL TRAINING AND EVALUATION
# ==========================================================

results = []
trained_models = {}

for name, algorithm in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    # Create pipeline
    model = Pipeline(steps=[
        ("preprocessing", clone(preprocessor)),
        ("classifier", algorithm)
    ])

    # Train the model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Prediction probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    auc = roc_auc_score(y_test, y_prob)

    # Display results
    print("Accuracy :", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    trained_models[name] = model

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Disease", "Disease"]
    )

    disp.plot(cmap="Blues")

    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{name.replace(' ', '_')}_confusion.png"
    )

    plt.show()

    # ROC curve
    RocCurveDisplay.from_predictions(
        y_test,
        y_prob,
        name=name
    )

    plt.title(f"ROC Curve - {name}")
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{name.replace(' ', '_')}_roc.png"
    )

    plt.show()

# ==========================================================
# 9. MODEL COMPARISON
# ==========================================================

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.sort_values(
        by="ROC-AUC",
        ascending=False
    ).to_string(index=False)
)

# Save comparison results
results_df.to_csv(
    f"{OUTPUT_DIR}/model_comparison.csv",
    index=False
)

# Accuracy comparison
plt.figure(figsize=(8, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Accuracy Comparison of ML Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/accuracy_comparison.png")
plt.show()

# Compare all evaluation metrics
results_plot = results_df.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_plot,
    x="Metric",
    y="Score",
    hue="Model"
)

plt.title("Performance Comparison of ML Models")
plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/performance_comparison.png")
plt.show()

# ==========================================================
# 10. SELECT AND SAVE BEST MODEL
# ==========================================================

# ROC-AUC used as primary selection criterion
best_model_name = results_df.loc[
    results_df["ROC-AUC"].idxmax(),
    "Model"
]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# Save model
joblib.dump(
    best_model,
    f"{OUTPUT_DIR}/best_heart_disease_model.pkl"
)

print("Best model saved successfully.")

# ==========================================================
# 11. NEW PATIENT PREDICTION
# ==========================================================

def predict_heart_disease(patient_data):

    patient_df = pd.DataFrame(
        [patient_data],
        columns=X.columns
    )

    prediction = best_model.predict(patient_df)[0]

    probability = best_model.predict_proba(
        patient_df
    )[0][1]

    print("\n========== PREDICTION RESULT ==========")

    if prediction == 1:
        print("Prediction: Possible Heart Disease")
    else:
        print("Prediction: No Heart Disease Detected")

    print(
        "Model estimated probability:",
        round(probability * 100, 2),
        "%"
    )

    print(
        "\nThis is an educational prediction, "
        "not a medical diagnosis."
    )


# ==========================================================
# 12. TAKE PATIENT DETAILS FROM USER
# ==========================================================

def get_patient_input():

    print("\n========== ENTER PATIENT DETAILS ==========")

    print("\nCategorical feature codes:")

    print("sex: 0 = Female, 1 = Male")
    print("cp: 0, 1, 2, 3")
    print("fbs: 0 = False, 1 = True")
    print("restecg: 0, 1, 2")
    print("exang: 0 = No, 1 = Yes")
    print("slope: 0, 1, 2")
    print("ca: 0, 1, 2, 3, 4")
    print("thal: 0, 1, 2, 3")

    patient_data = {}

    for column in X.columns:

        while True:

            try:
                value = float(input(f"Enter {column}: "))

                if value < X[column].min() or value > X[column].max():
                    print(
                        f"Enter a value between "
                        f"{X[column].min()} and {X[column].max()}."
                    )
                    continue

                if column in categorical_features and value not in X[column].unique():
                    print("Enter a valid category code.")
                    continue

                patient_data[column] = value
                break

            except ValueError:
                print("Please enter a valid number.")

    predict_heart_disease(patient_data)


# ==========================================================
# 13. RUN PREDICTION
# ==========================================================

choice = input(
    "\nDo you want to predict a new patient? (yes/no): "
).strip().lower()

if choice == "yes":
    get_patient_input()

print("\n========== PROJECT COMPLETED ==========")
