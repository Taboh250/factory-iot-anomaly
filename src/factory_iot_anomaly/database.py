import sqlite3
from pathlib import Path

# Define project root directory

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Define database file location

DB_PATH = PROJECT_ROOT / "database" / "factory_iot.db"

print("Database location:", DB_PATH)

# Establish database connection

def get_connection():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)

    return connection

# Initialize the database

def initialize_database():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sensor_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            temperature REAL NOT NULL,
            humidity REAL NOT NULL,
            sound REAL NOT NULL,
            prediction INTEGER NOT NULL,
            anomaly_score REAL NOT NULL,
            latency_ms REAL NOT NULL
        )
    """)

    connection.commit()

    connection.close()

    print("Database table created successfully!")

# Insert sensor readings and model predictions

def insert_prediction(
    timestamp,
    temperature,
    humidity,
    sound,
    prediction,
    anomaly_score,
    latency_ms
):
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO sensor_readings (
                timestamp,
                temperature,
                humidity,
                sound,
                prediction,
                anomaly_score,
                latency_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            temperature,
            humidity,
            sound,
            prediction,
            anomaly_score,
            latency_ms
        ))

        connection.commit()

    finally:
        connection.close()

# Retrieve stored sensor readings

def get_sensor_readings():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT * FROM sensor_readings
            ORDER BY id DESC
        """)

        records = cursor.fetchall()

        return records

    finally:
        connection.close()

# Retrieve historical prediction statistics

def get_prediction_statistics():

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                COUNT(*),
                SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END),
                AVG(latency_ms),
                MAX(latency_ms),
                MIN(latency_ms)
            FROM sensor_readings
        """)

        statistics = cursor.fetchone()

        return statistics

    finally:

        connection.close()

# Retrieve recent production data statistics

def get_recent_sensor_statistics(limit=100):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                COUNT(*),
                AVG(temperature),
                AVG(humidity),
                AVG(sound)
            FROM (
                SELECT temperature, humidity, sound
                FROM sensor_readings
                ORDER BY id DESC
                LIMIT ?
            )
        """, (limit,))

        statistics = cursor.fetchone()

        return statistics

    finally:
        connection.close()
        
# Clear database test records

def clear_sensor_readings():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("DELETE FROM sensor_readings")

        connection.commit()

        print("All test records deleted successfully!")

    finally:
        connection.close()

if __name__ == "__main__":

    initialize_database()    

    records = get_sensor_readings()

    print("\nStored sensor readings:")

    for record in records:
        print(record)

    print("\nTotal stored records:", len(records))

# Retrieve the latest sensor readings for dashboard visualization

def get_recent_sensor_readings(limit=100):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT timestamp, temperature, humidity,
                   sound, prediction, anomaly_score
            FROM sensor_readings
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))

        records = cursor.fetchall()

        return records[::-1]

    finally:
        connection.close()