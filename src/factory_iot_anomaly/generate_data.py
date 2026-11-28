# importing the required libraries
import numpy as np
import pandas as pd
from pathlib import Path
# Simulation configuration
SEED = 42
N_SAMPLES = 100_000
ANOMALY_RATIO = 0.05

# Initialize random number generator
rng = np.random.default_rng(SEED)

# Calculate number of observations
n_anomalies = int(N_SAMPLES * ANOMALY_RATIO)
n_normal = N_SAMPLES - n_anomalies

# Generate normal sensor measurements

normal_temperature = rng.normal(
    loc=65, scale=3, size=n_normal
)

normal_humidity = rng.normal(
    loc=45, scale=5, size=n_normal
)

normal_sound = rng.normal(
    loc=70, scale=4, size=n_normal
)

# Generate abnormal sensor measurements

anomaly_temperature = rng.normal(
    loc=90, scale=5, size=n_anomalies
)

anomaly_humidity = rng.normal(
    loc=75, scale=8, size=n_anomalies
)

anomaly_sound = rng.normal(
    loc=100, scale=6, size=n_anomalies
)
# Ensure physically meaningful humidity values

normal_humidity = np.clip(normal_humidity, 0, 100)
anomaly_humidity = np.clip(anomaly_humidity, 0, 100)

# Create normal sensor dataset

normal_data = pd.DataFrame({
    "temperature": normal_temperature,
    "humidity": normal_humidity,
    "sound": normal_sound,
    "anomaly": 0
})

# Create abnormal sensor dataset

anomaly_data = pd.DataFrame({
    "temperature": anomaly_temperature,
    "humidity": anomaly_humidity,
    "sound": anomaly_sound,
    "anomaly": 1
})

# Combine normal and abnormal datasets

data = pd.concat(
    [normal_data, anomaly_data],
    ignore_index=True
)
# Shuffle the dataset

data = data.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# Perform basic data quality checks

print("Dataset shape:", data.shape)

print("\nFirst five observations:")
print(data.head().to_string())

print("\nMissing values:")
print(data.isnull().sum())

print("\nAnomaly distribution:")
print(data["anomaly"].value_counts())

print("\nStatistical summary:")
print(data.describe())

# Define the project root directory

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Define the output file path

output_path = PROJECT_ROOT / "data" / "sensor_data.csv"

# Save the dataset

data.to_csv(output_path, index=False)

print("\nDataset saved successfully!")
print("File location:", output_path)
