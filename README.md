# Factory IoT Anomaly Detection and Monitoring System

**University:** IU International University of Applied Sciences  
**Module:** From Model to Production (DLBDSMTP01)  
**Project:** Predictive Model Deployment and Monitoring

## 1. Project Overview

This project implements an end-to-end machine learning system for detecting anomalies in simulated industrial IoT sensor data.

The system integrates a trained Isolation Forest model into a REST API, processes incoming sensor readings, stores prediction results in a database, and provides real-time monitoring through an interactive dashboard.

## 2. Project Objectives

- Generate and process simulated industrial sensor data.
- Train, optimize and evaluate an anomaly detection model.
- Deploy the trained model as a REST API.
- Simulate continuous sensor data streaming.
- Store sensor readings and prediction results.
- Monitor system performance and data drift.
- Demonstrate system reliability and recovery.

## 3. System Architecture

```text
Simulated IoT Sensors
         |
         v
  Stream Generator
         |
         v
     FastAPI
         |
         v
  Isolation Forest
         |
         v
   SQLite Database
         |
         v
  Monitoring Endpoints
         |
         v
 Streamlit Dashboard
```

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Scikit-learn | Machine learning |
| Isolation Forest | Anomaly detection |
| Pandas | Data processing |
| Joblib | Model serialization |
| FastAPI | Model serving |
| Pydantic | Input validation |
| Uvicorn | API server |
| SQLite | Persistent data storage |
| Streamlit | Monitoring dashboard |
| Plotly | Interactive visualization |
| uv | Dependency management |
| Git and GitHub | Version control |

## 5. Sensor Features

| Feature | Unit |
|---|---|
| Temperature | °C |
| Humidity | % |
| Sound | dB |

Prediction labels:

- 0: Normal
- 1: Anomaly

## 6. Model Evaluation

The optimized Isolation Forest model achieved the following results on the held-out synthetic test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 99.95% |
| Precision | 99.60% |
| Recall | 99.33% |
| F1-score | 99.47% |

These results reflect performance on simulated data and do not establish equivalent performance in real industrial environments.

## 7. Installation

Install Python, Git and uv before running the project.

Clone the repository and navigate into the project directory.

```bash
cd factory-iot-anomaly
uv sync
```

## 8. Running the Application

Open three separate terminals in the project root.

### Terminal 1 — FastAPI Backend

```bash
uv run uvicorn factory_iot_anomaly.app:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### Terminal 2 — Monitoring Dashboard

```bash
uv run streamlit run src/factory_iot_anomaly/dashboard.py
```

Dashboard:

http://localhost:8501

### Terminal 3 — Sensor Data Streaming

```bash
uv run python -m factory_iot_anomaly.stream_generator
```

## 9. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Backend availability |
| POST | /predict | Sensor anomaly prediction |
| GET | /metrics | System performance metrics |
| GET | /drift | Data drift monitoring |
| GET | /readings | Stored sensor readings |

## 10. Monitoring Components

The dashboard monitors:

- Backend availability
- Total predictions
- Normal readings
- Detected anomalies
- Anomaly rate
- Average prediction latency
- Session error rate
- Feature mean deviations
- Live sensor measurements

Data drift is monitored using a rolling window of 100 readings and a deviation threshold of 10%.

## 11. Reliability Testing

The following functionalities were tested:

- Normal sensor prediction
- Anomaly detection
- Invalid input rejection (HTTP 422)
- Data drift detection
- Data drift recovery
- Backend restart and recovery
- Sensor stream interruption and recovery
- Persistent database storage

## 12. Data Drift Simulation

Stop normal sensor streaming and execute:

```bash
uv run python -c "import requests; [requests.post('http://127.0.0.1:8000/predict', json={'temperature':150,'humidity':95,'sound':160}).raise_for_status() for _ in range(30)]"
```
Alternatively, simulate a sustained temperature drift using the dedicated script:

```bash
uv run python -m factory_iot_anomaly.drift_simulator
```

Observe the drift warning on the dashboard.

Restart normal sensor streaming to observe recovery as new readings progressively replace abnormal readings in the rolling monitoring window.

## 13. Limitations and Future Improvements

- The system uses simulated industrial sensor data.
- Drift detection is based on feature mean deviations.
- Automatic model retraining is not implemented.
- Backend restart is performed manually.
- Production-grade authentication and security require further development.
- SQLite may present scalability limitations under heavy concurrent workloads.
- Dedicated alerts for interrupted sensor streaming could be added.

## 14. Conclusion

This project demonstrates the transition from a trained machine learning model to an integrated, monitored and reproducible application.

It combines model serving, persistent storage, continuous data acquisition, input validation, performance monitoring and data drift detection within an end-to-end machine learning prototype.

## 15. Academic Purpose

This project was developed for academic purposes as part of the From Model to Production module at IU International University of Applied Sciences.