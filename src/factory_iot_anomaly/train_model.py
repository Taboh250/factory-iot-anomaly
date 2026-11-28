import pandas as pd
import joblib
import time
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
# Project configuration

# Project configuration

SEED = 42
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15
CONTAMINATION = 0.05
N_ESTIMATORS = 100

# Define project paths

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "sensor_data.csv"

MODEL_PATH = PROJECT_ROOT / "models" / "isolation_forest.joblib"

# Load the generated sensor dataset

data = pd.read_csv(DATA_PATH)

# Verify the dataset

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

print("\nFirst five observations:")
print(data.head().to_string())

print("\nMaximum humidity:", data["humidity"].max())

# Separate input features and ground truth

FEATURES = ["temperature", "humidity", "sound"]

X = data[FEATURES]
y = data["anomaly"]

print("\nFeatures shape:", X.shape)
print("Labels shape:", y.shape)

# First split: Training and temporary datasets

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    train_size=TRAIN_SIZE,
    random_state=SEED,
    stratify=y
)

# Second split: Validation and testing datasets

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
    random_state=SEED,
    stratify=y_temp
)

# Verify dataset dimensions

print("\nTraining features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Testing features:", X_test.shape)

print("\nTraining labels:", y_train.shape)
print("Validation labels:", y_val.shape)
print("Testing labels:", y_test.shape)

# Verify class distributions

print("\nTraining distribution:")
print(y_train.value_counts())

print("\nValidation distribution:")
print(y_val.value_counts())

print("\nTesting distribution:")
print(y_test.value_counts())

# Initialize the Isolation Forest model

model = IsolationForest(
    n_estimators=N_ESTIMATORS,
    contamination=CONTAMINATION,
    max_samples="auto",
    random_state=SEED
)
# Train the Isolation Forest model

model.fit(X_train)

# Calculate training baseline statistics

baseline_means = X_train.mean().to_dict()

print("\nTraining baseline means:")
print(baseline_means)

# Define baseline artifact location
BASELINE_PATH = PROJECT_ROOT / "models" / "training_baseline.joblib"

# Save training baseline statistics
joblib.dump(baseline_means, BASELINE_PATH)

print("\nTraining baseline saved successfully!")
print("Baseline location:", BASELINE_PATH)

print("\nModel training completed successfully!")

print("Number of trained trees:", len(model.estimators_))

print("Samples per tree:", model.max_samples_)

# Generate predictions on the validation dataset

y_val_pred = model.predict(X_val)

print("\nFirst 10 validation predictions:")
print(y_val_pred[:10])

# Convert Isolation Forest predictions to binary labels

y_val_pred = (y_val_pred == -1).astype(int)

print("\nConverted validation predictions:")
print(y_val_pred[:10])

# Evaluate baseline model on validation data

print("\nValidation performance:")

print("Accuracy:", accuracy_score(y_val, y_val_pred))

print("Precision:", precision_score(y_val, y_val_pred))

print("Recall:", recall_score(y_val, y_val_pred))

print("F1-score:", f1_score(y_val, y_val_pred))

print("\nConfusion matrix:")
print(confusion_matrix(y_val, y_val_pred))

# Hyperparameter configurations

configurations = [
    {"n_estimators": 100, "max_samples": 256},
    {"n_estimators": 200, "max_samples": 256},
    {"n_estimators": 100, "max_samples": 512},
    {"n_estimators": 200, "max_samples": 512}
]

# Store experimental results

results = []

# Store the best performing model

best_model = None
best_f1 = -1.0

print("\nHyperparameter configurations:")

for config in configurations:
    print(config)

    # Train and evaluate each candidate model

for config in configurations:

    candidate_model = IsolationForest(
        n_estimators=config["n_estimators"],
        max_samples=config["max_samples"],
        contamination=CONTAMINATION,
        random_state=SEED
    )

    # Measure training time

    start_time = time.perf_counter()

    candidate_model.fit(X_train)

    training_time = time.perf_counter() - start_time

        # Measure prediction time

    start_time = time.perf_counter()

    predictions = candidate_model.predict(X_val)

    prediction_time = time.perf_counter() - start_time

    # Convert predictions to binary labels

    predictions = (predictions == -1).astype(int)

    # Average prediction time per observation (ms)

    latency_ms = (prediction_time / len(X_val)) * 1000

        # Calculate evaluation metrics

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(y_val, predictions)

    recall = recall_score(y_val, predictions)

    f1 = f1_score(y_val, predictions)

        # Store model performance

    results.append({
        "n_estimators": config["n_estimators"],
        "max_samples": config["max_samples"],
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "training_time_s": training_time,
        "latency_ms": latency_ms
    })

        # Select the best performing model

    if f1 > best_f1:

        best_f1 = f1

        best_model = candidate_model
# Display hyperparameter optimization results

results_df = pd.DataFrame(results)

print("\nHyperparameter optimization results:")

print(results_df.to_string(index=False))

print("\nBest validation F1-score:", best_f1)

print("\nBest model configuration:")

print("Number of trees:", best_model.n_estimators)

print("Samples per tree:", best_model.max_samples_)

# Generate predictions on the independent test dataset

y_test_pred = best_model.predict(X_test)

# Convert predictions to binary labels

y_test_pred = (y_test_pred == -1).astype(int)

# Evaluate the final selected model

print("\nFinal test performance:")

print("Accuracy:", accuracy_score(y_test, y_test_pred))

print("Precision:", precision_score(y_test, y_test_pred))

print("Recall:", recall_score(y_test, y_test_pred))

print("F1-score:", f1_score(y_test, y_test_pred))

print("\nTest confusion matrix:")

print(confusion_matrix(y_test, y_test_pred))

# Define model storage path

model_path = PROJECT_ROOT / "models" / "isolation_forest.joblib"

model_path.parent.mkdir(parents=True, exist_ok=True)

# Save the best trained model

joblib.dump(best_model, model_path)

print("\nModel saved successfully!")

print("Model location:", model_path)

# Load the saved model

loaded_model = joblib.load(model_path)

print("\nModel loaded successfully!")

# Verify prediction consistency

original_predictions = best_model.predict(X_test)

loaded_predictions = loaded_model.predict(X_test)

identical = (
    original_predictions == loaded_predictions
).all()

print("Predictions are identical:", identical)

