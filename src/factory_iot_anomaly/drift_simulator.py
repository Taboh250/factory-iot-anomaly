import requests
import time
import random

API_URL = "http://127.0.0.1:8000/predict"

NUMBER_OF_READINGS = 100

for i in range(NUMBER_OF_READINGS):

    sensor_data = {
        "temperature": round(random.uniform(90, 100), 2),
        "humidity": round(random.uniform(44, 49), 2),
        "sound": round(random.uniform(69, 74), 2)
    }

    response = requests.post(
        API_URL, json=sensor_data, timeout=10
    )

    response.raise_for_status()

    print(f"Reading {i + 1}: {sensor_data}")
    print(f"Response: {response.json()}")

    time.sleep(0.5)

print("Drift simulation completed.")

