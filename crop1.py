
# Install necessary libraries
# Run the following command in your activated virtual environment:
# python -m pip install pandas numpy scikit-learn matplotlib seaborn joblib scipy

# Import libraries
import os
import shutil
import joblib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Set project folder
BASE_DIR = Path(__file__).resolve().parent

# CSV filename is 'Crop_recommendation.csv'
csv_filename = BASE_DIR / 'Crop_recommendation.csv'

# Model filename
model_filename = BASE_DIR / 'crop_recommendation_model.pkl'

# Backup filename
backup_filename = BASE_DIR / 'crop_recommendation_model_backup.pkl'


# Check if dataset exists
if not csv_filename.exists():
    raise FileNotFoundError(
        f"Dataset not found: {csv_filename}\n"
        "Make sure Crop_recommendation.csv is inside your Harvest-IQ folder."
    )


# Upload dataset
df = pd.read_csv(csv_filename)


# Displaying basic info
print("\n========== DATASET INFORMATION ==========")

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:\n", df.isnull().sum())

print("\nNumber of specimens:", len(df))


# Validate dataset columns
required_columns = [
    'N', 'P', 'K', 'temperature',
    'humidity', 'ph', 'rainfall', 'label'
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Dataset is missing required columns: {missing_columns}"
    )


# Check missing values
if df[required_columns].isnull().any().any():
    raise ValueError(
        "Dataset contains missing values. Please clean the dataset before training."
    )


# Check numeric features
feature_columns = [
    'N', 'P', 'K', 'temperature',
    'humidity', 'ph', 'rainfall'
]

for col in feature_columns:
    df[col] = pd.to_numeric(df[col], errors='raise')


# Visualizing correlations
plt.figure(figsize=(8, 6))

sns.heatmap(
    df.drop('label', axis=1).corr(),
    annot=True,
    cmap="YlGnBu",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    BASE_DIR / 'crop_correlation_heatmap.png',
    bbox_inches='tight',
    dpi=300
)

plt.close()


# Visualizing crop distribution
plt.figure(figsize=(12, 6))

sns.countplot(
    y='label',
    data=df,
    order=df['label'].value_counts().index
)

plt.title("Crop Distribution")
plt.tight_layout()

plt.savefig(
    BASE_DIR / 'crop_distribution.png',
    bbox_inches='tight',
    dpi=300
)

plt.close()


# Split features and target
X = df.drop('label', axis=1)
y = df['label']


# Split into training and test sets (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\n========== DATA SPLITTING ==========")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Number of features:", X.shape[1])
print("Number of crop classes:", y.nunique())


# Initialize RandomForest with class_weight='balanced' to handle imbalance
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)


# Train original Random Forest model
print("\n========== TRAINING ORIGINAL MODEL ==========")

model.fit(X_train, y_train)


# Evaluate model
y_pred_original = model.predict(X_test)

original_accuracy = accuracy_score(
    y_test,
    y_pred_original
)

original_train_accuracy = accuracy_score(
    y_train,
    model.predict(X_train)
)

print("\nOriginal Model Test Accuracy:",
      f"{original_accuracy * 100:.2f}%")

print("Original Model Training Accuracy:",
      f"{original_train_accuracy * 100:.2f}%")


# Cross-validation for original model
print("\n========== ORIGINAL MODEL CROSS-VALIDATION ==========")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

original_cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1
)

print("Original Model CV Scores:", original_cv_scores)

print(
    "Original Model Mean CV Accuracy:",
    f"{original_cv_scores.mean() * 100:.2f}%"
)

print(
    "Original Model CV Standard Deviation:",
    f"{original_cv_scores.std() * 100:.2f}%"
)


# Hyperparameter tuning
print("\n========== RANDOM FOREST HYPERPARAMETER TUNING ==========")

param_grid = {
    'n_estimators': [100, 200, 300, 400, 500],
    'max_depth': [None, 10, 20, 30, 40],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None],
    'class_weight': ['balanced', 'balanced_subsample']
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ),
    param_distributions=param_grid,
    n_iter=30,
    cv=cv,
    scoring='accuracy',
    random_state=42,
    n_jobs=-1,
    verbose=1,
    refit=True
)

random_search.fit(X_train, y_train)


# Get best model
best_model = random_search.best_estimator_


print("\nBest Parameters:")
print(random_search.best_params_)

print(
    "\nBest Cross-Validation Accuracy:",
    f"{random_search.best_score_ * 100:.2f}%"
)


# Evaluate tuned model
print("\n========== EVALUATING TUNED MODEL ==========")

y_pred = best_model.predict(X_test)

tuned_accuracy = accuracy_score(
    y_test,
    y_pred
)

tuned_train_accuracy = accuracy_score(
    y_train,
    best_model.predict(X_train)
)

print(
    "Tuned Model Test Accuracy:",
    f"{tuned_accuracy * 100:.2f}%"
)

print(
    "Tuned Model Training Accuracy:",
    f"{tuned_train_accuracy * 100:.2f}%"
)


# Classification report
tuned_report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\nClassification Report:\n")
print(tuned_report)


# Confusion matrix
class_labels = best_model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_labels
)

plt.figure(figsize=(16, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap="YlGnBu",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Tuned Random Forest Confusion Matrix")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    BASE_DIR / 'crop_confusion_matrix.png',
    bbox_inches='tight',
    dpi=300
)

plt.close()


# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance.to_string(index=False))


# Feature importance visualization
plt.figure(figsize=(10, 6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig(
    BASE_DIR / 'crop_feature_importance.png',
    bbox_inches='tight',
    dpi=300
)

plt.close()


# Model comparison
print("\n========== MODEL COMPARISON ==========")

accuracy_improvement = (
    tuned_accuracy - original_accuracy
) * 100

print(
    "Original Model Accuracy:",
    f"{original_accuracy * 100:.2f}%"
)

print(
    "Tuned Model Accuracy:",
    f"{tuned_accuracy * 100:.2f}%"
)

print(
    "Accuracy Improvement:",
    f"{accuracy_improvement:.2f} percentage points"
)

print(
    "Original Model CV Accuracy:",
    f"{original_cv_scores.mean() * 100:.2f}%"
)

print(
    "Tuned Model CV Accuracy:",
    f"{random_search.best_score_ * 100:.2f}%"
)


# Saving the trained model
print("\n========== SAVING TUNED MODEL ==========")

# Create a backup of the existing model before replacing it
if model_filename.exists():

    if not backup_filename.exists():

        shutil.copy2(
            model_filename,
            backup_filename
        )

        print("Original model backup created.")

    else:
        print("Existing model backup preserved.")

# Always save the tuned model using the original filename
joblib.dump(
    best_model,
    model_filename
)

print(
    "Tuned model saved successfully:",
    model_filename
)


# Function to predict crop for new inputs
def recommend_crop(input_features):
    """
    input_features: list of [N, P, K, temperature, humidity, ph, rainfall]
    """

    if len(input_features) != len(X.columns):
        raise ValueError(
            f"Expected {len(X.columns)} input values, "
            f"but received {len(input_features)}."
        )

    input_array = pd.DataFrame(
        [input_features],
        columns=X.columns
    )

    # Check if values are within reasonable ranges
    df_stats = X.describe()

    for i, col in enumerate(X.columns):

        min_val = df_stats[col]['min']
        max_val = df_stats[col]['max']

        if (
            input_features[i] < min_val
            or input_features[i] > max_val
        ):
            print(
                f"Warning: {col} value {input_features[i]} "
                f"is outside training range ({min_val}-{max_val})"
            )

    predicted_crop = best_model.predict(input_array)

    return predicted_crop[0]


# Example usage
sample_input = [90, 42, 43, 20.5, 82, 6.5, 200]

print(
    f"\nRecommended Crop: {recommend_crop(sample_input)}"
)


# Saving evaluation report
report = f"""
========== HARVEST-IQ RANDOM FOREST EVALUATION ==========

DATASET INFORMATION

Total samples: {len(df)}
Training samples: {len(X_train)}
Testing samples: {len(X_test)}
Number of features: {X.shape[1]}
Number of crop classes: {y.nunique()}


ORIGINAL MODEL PERFORMANCE

Original Model Training Accuracy:
{original_train_accuracy * 100:.2f}%

Original Model Test Accuracy:
{original_accuracy * 100:.2f}%

Original Model Cross-Validation Scores:
{original_cv_scores}

Original Model Mean CV Accuracy:
{original_cv_scores.mean() * 100:.2f}%

Original Model CV Standard Deviation:
{original_cv_scores.std() * 100:.2f}%


TUNED MODEL PERFORMANCE

Tuned Model Training Accuracy:
{tuned_train_accuracy * 100:.2f}%

Tuned Model Test Accuracy:
{tuned_accuracy * 100:.2f}%

Tuned Model Cross-Validation Accuracy:
{random_search.best_score_ * 100:.2f}%

Tuned Model Best Parameters:
{random_search.best_params_}


MODEL COMPARISON

Original Model Accuracy:
{original_accuracy * 100:.2f}%

Tuned Model Accuracy:
{tuned_accuracy * 100:.2f}%

Accuracy Improvement:
{accuracy_improvement:.2f} percentage points


CLASSIFICATION REPORT

{tuned_report}


FEATURE IMPORTANCE

{feature_importance.to_string(index=False)}


EXAMPLE PREDICTION

Input Features:
{sample_input}

Recommended Crop:
{recommend_crop(sample_input)}


MODEL SAVING INFORMATION

Model filename:
crop_recommendation_model.pkl

The tuned model was saved regardless of whether its accuracy
was higher, equal to, or lower than the original model.

=========================================================
"""


with open(
    BASE_DIR / 'crop_evaluation_report.txt',
    'w',
    encoding='utf-8'
) as file:

    file.write(report)


print("\nEvaluation report saved as: crop_evaluation_report.txt")

print("\nConfusion matrix saved as: crop_confusion_matrix.png")

print("\nCorrelation heatmap saved as: crop_correlation_heatmap.png")

print("\nCrop distribution saved as: crop_distribution.png")

print("\nFeature importance saved as: crop_feature_importance.png")


print("\n========== EVALUATION COMPLETED ==========")
