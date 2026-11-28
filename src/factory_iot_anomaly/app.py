# Import FastAPI
from fastapi import FastAPI, HTTPException
from pathlib import Path
import joblib
from pydantic import BaseModel, Field
import pandas as pd
import time
from datetime import datetime, timezone
from factory_iot_anomaly.database import (
    initialize_database,
    insert_prediction,
    get_prediction_statistics
)
from factory_iot_anomaly.database import get_recent_sensor_statistics
from factory_iot_anomaly.database import get_recent_sensor_readings

# Define the project root directory

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Define the trained model location

MODEL_PATH = PROJECT_ROOT / "models" / "isolation_forest.joblib"

# Load the trained model

model = joblib.load(MODEL_PATH)

# Define training baseline location

BASELINE_PATH = PROJECT_ROOT / "models" / "training_baseline.joblib"

# Load training baseline statistics

baseline_means = joblib.load(BASELINE_PATH)

print("Training baseline loaded successfully!")

print("Isolation Forest model loaded successfully!")

# Automatically initialize the database

initialize_database()

# Initialize the FastAPI application

app = FastAPI(
    title="Factory IoT Anomaly Detection API",
    description="Real-time anomaly detection for factory sensor data",
    version="1.0.0"
)

# System monitoring counters

TOTAL_REQUESTS = 0
SUCCESSFUL_REQUESTS = 0
FAILED_REQUESTS = 0

# Data drift monitoring configuration

DRIFT_THRESHOLD = 10.0

DRIFT_WINDOW_SIZE = 100

# Calculate percentage deviation from training baseline

def calculate_drift(baseline_mean, current_mean):

    deviation = (
        abs(current_mean - baseline_mean)
        / abs(baseline_mean)
    ) * 100

    return round(deviation, 2)

# Define and validate incoming sensor data

class SensorReading(BaseModel):

    temperature: float = Field(ge=-50, le=200)

    humidity: float = Field(ge=0, le=100)

    sound: float = Field(ge=0, le=180)

# Health check endpoint

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Factory IoT Anomaly Detection API"
    }

# Prediction endpoint

@app.post("/predict")
def predict(reading: SensorReading):

    global TOTAL_REQUESTS
    global SUCCESSFUL_REQUESTS
    global FAILED_REQUESTS

    start_time = time.perf_counter()
    TOTAL_REQUESTS += 1
    try:
        # raise RuntimeError("Simulated prediction failure")

        # Convert incoming sensor data into a DataFrame
        input_data = pd.DataFrame([{
            "temperature": reading.temperature,
            "humidity": reading.humidity,
            "sound": reading.sound
        }])

        # Generate model prediction

        raw_prediction = model.predict(input_data)[0]

        # Calculate anomaly score

        anomaly_score = -model.decision_function(input_data)[0]

        # Convert Isolation Forest output into binary labels

        prediction = 1 if raw_prediction == -1 else 0

        # Calculate prediction latency in milliseconds

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Generate UTC timestamp

        timestamp = datetime.now(timezone.utc).isoformat()

        # Store prediction in SQLite database

        insert_prediction(
            timestamp=timestamp,
            temperature=reading.temperature,
            humidity=reading.humidity,
            sound=reading.sound,
            prediction=prediction,
            anomaly_score=float(anomaly_score),
            latency_ms=latency_ms
        )
        # Increment successful request counter

        SUCCESSFUL_REQUESTS += 1

        # Return prediction result
        return {
            "prediction": prediction,
            "status": "anomaly" if prediction == 1 else "normal",
            "anomaly_score": float(anomaly_score),
            "latency_ms": round(latency_ms, 3)
        }
    except Exception as error:

        FAILED_REQUESTS += 1

        print("Prediction error:", error)

        raise HTTPException(
            status_code=500,
            detail="Prediction processing failed"
        ) from error
    
# System monitoring endpoint

# System monitoring endpoint

@app.get("/metrics")
def get_metrics():

    # Calculate current-session error rate

    error_rate = (
        FAILED_REQUESTS / TOTAL_REQUESTS * 100
        if TOTAL_REQUESTS > 0 else 0
    )

    # Retrieve historical database statistics

    statistics = get_prediction_statistics()

    # Unpack database statistics

    total_predictions, normal_predictions, anomaly_predictions, avg_latency, max_latency, min_latency = statistics

    # Calculate historical anomaly rate

    anomaly_rate = (
        anomaly_predictions / total_predictions * 100
        if total_predictions > 0 else 0
    )

    return {
        "total_requests": TOTAL_REQUESTS,
        "successful_requests": SUCCESSFUL_REQUESTS,
        "failed_requests": FAILED_REQUESTS,
        "error_rate_percent": round(error_rate, 2),

        "total_stored_predictions": total_predictions,
        "normal_predictions": normal_predictions or 0,
        "anomaly_predictions": anomaly_predictions or 0,
        "anomaly_rate_percent": round(anomaly_rate, 2),

        "average_latency_ms": round(avg_latency or 0, 3),
        "maximum_latency_ms": round(max_latency or 0, 3),
        "minimum_latency_ms": round(min_latency or 0, 3)
    }
# Data drift monitoring endpoint

@app.get("/drift")
def get_drift():

    count, temperature, humidity, sound = (
        get_recent_sensor_statistics(DRIFT_WINDOW_SIZE)
    )

    if count < DRIFT_WINDOW_SIZE:
        return {
            "status": "insufficient_data",
            "available_records": count,
            "required_records": DRIFT_WINDOW_SIZE
        }

    current_means = {
        "temperature": temperature,
        "humidity": humidity,
        "sound": sound
    }

    drift_results = {}

    for feature, current_mean in current_means.items():

        baseline_mean = baseline_means[feature]

        deviation = calculate_drift(
            baseline_mean, current_mean
        )

        drift_results[feature] = {
            "training_mean": round(baseline_mean, 4),
            "production_mean": round(current_mean, 4),
            "deviation_percent": deviation,
            "drift_detected": deviation > DRIFT_THRESHOLD
        }

    overall_drift = any(
        result["drift_detected"]
        for result in drift_results.values()
    )

    return {
        "records_analyzed": count,
        "threshold_percent": DRIFT_THRESHOLD,
        "overall_drift_detected": overall_drift,
        "features": drift_results
    }

# Provide recent sensor readings for dashboard visualization

@app.get("/readings")
def get_readings():

    records = get_recent_sensor_readings(limit=100)

    return {
        "total_readings": len(records),
        "readings": [
            {
                "timestamp": record[0],
                "temperature": record[1],
                "humidity": record[2],
                "sound": record[3],
                "prediction": record[4],
                "anomaly_score": record[5]
            }
            for record in records
        ]
    }
