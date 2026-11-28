# Import required libraries

import random   
import time 
import requests

# Streaming configuration

API_URL = "http://127.0.0.1:8000/predict"

STREAM_INTERVAL = 2

ANOMALY_PROBABILITY = 0.05

# Generate simulated sensor readings

def generate_sensor_reading():

    is_anomaly = random.random() < ANOMALY_PROBABILITY

    if is_anomaly:

        temperature = random.gauss(95, 5)
        humidity = random.gauss(85, 5)
        sound = random.gauss(110, 5)

    else:

        temperature = random.gauss(65, 5)
        humidity = random.gauss(45, 5)
        sound = random.gauss(70, 5)

    return {
        "temperature": round(temperature, 2),
        "humidity": round(humidity, 2),
        "sound": round(sound, 2)
    }

# Send sensor readings to FastAPI

def send_sensor_reading(sensor_data):

    response = requests.post(
        API_URL,
        json=sensor_data,
        timeout=5
    )

    return response# Send sensor readings to FastAPI

def send_sensor_reading(sensor_data):

    response = requests.post(
        API_URL,
        json=sensor_data,
        timeout=5
    )

    return response

# Continuous sensor streaming

def start_streaming():

    print("Starting factory IoT sensor streaming...")

    while True:

        sensor_data = generate_sensor_reading()

        try:

            response = send_sensor_reading(sensor_data)

            response.raise_for_status()

            print("Sensor reading:", sensor_data)

            print("Prediction:", response.json())

        except requests.exceptions.RequestException as error:

            print("Communication error:", error)

        time.sleep(STREAM_INTERVAL)

# Main entry point

if __name__ == "__main__":
    start_streaming()
