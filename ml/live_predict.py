
import sys
import time
from pathlib import Path
from collections import deque

import joblib
import pandas as pd
import serial


# --------------------------------------------------
# Project Path
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.append(str(BASE_DIR))

from analysis.preprocessing import preprocess
from analysis.features import extract_features


# --------------------------------------------------
# Serial Configuration
# --------------------------------------------------

SERIAL_PORT = "/dev/cu.usbserial-110"
BAUD_RATE = 115200


# --------------------------------------------------
# Window Configuration
# --------------------------------------------------

WINDOW_SECONDS = 2

TARGET_SAMPLING_RATE = 300

BUFFER_SIZE = WINDOW_SECONDS * TARGET_SAMPLING_RATE


# --------------------------------------------------
# ML Files
# --------------------------------------------------

MODEL_PATH = BASE_DIR / "ml" / "isolation_forest.pkl"

SCALER_PATH = BASE_DIR / "ml" / "scaler.pkl"

FEATURE_COLUMNS_PATH = BASE_DIR / "ml" / "feature_columns.pkl"

THRESHOLD_PATH = BASE_DIR / "ml" / "threshold.pkl"


# --------------------------------------------------
# Load ML Components
# --------------------------------------------------

print("\nLoading ML model...")

model = joblib.load(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)

feature_columns = joblib.load(
    FEATURE_COLUMNS_PATH
)

threshold = float(
    joblib.load(THRESHOLD_PATH)
)

print("Model Loaded Successfully.")

print(f"Features Loaded : {len(feature_columns)}")

print(f"Threshold       : {threshold:.6f}")


# --------------------------------------------------
# Serial Connection
# --------------------------------------------------

print(f"\nConnecting to {SERIAL_PORT}...")

ser = serial.Serial(
    SERIAL_PORT,
    BAUD_RATE,
    timeout=1
)

time.sleep(2)

print("ESP32 Connected.")

print("\nWaiting for 2-second buffer to fill...\n")


# --------------------------------------------------
# Rolling Buffer
# --------------------------------------------------

buffer = deque(
    maxlen=BUFFER_SIZE
)

last_prediction_time = 0


# --------------------------------------------------
# Live Prediction Loop
# --------------------------------------------------

while True:

    try:

        # ------------------------------------------
        # Read ESP32 Serial Data
        # ------------------------------------------

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if not line:
            continue

        values = line.split(",")

        # ESP32 sends:
        # ax, ay, az, temperature

        if len(values) != 4:
            continue

        try:

            ax = float(values[0])
            ay = float(values[1])
            az = float(values[2])
            temperature = float(values[3])

        except ValueError:

            continue


        # ------------------------------------------
        # Add Sample To Buffer
        # ------------------------------------------

        timestamp = time.time()

        buffer.append([
            timestamp,
            ax,
            ay,
            az,
            temperature
        ])


        # ------------------------------------------
        # Wait For Full Buffer
        # ------------------------------------------

        if len(buffer) < BUFFER_SIZE:
            continue


        # ------------------------------------------
        # Predict Once Per Second
        # ------------------------------------------

        current_time = time.time()

        if current_time - last_prediction_time < 1:
            continue

        last_prediction_time = current_time


        # ------------------------------------------
        # Create DataFrame
        # ------------------------------------------

        df = pd.DataFrame(
            list(buffer),
            columns=[
                "timestamp",
                "ax",
                "ay",
                "az",
                "temperature"
            ]
        )


        # ------------------------------------------
        # Normalize Timestamp
        # ------------------------------------------

        df["timestamp"] = (
            df["timestamp"]
            - df["timestamp"].iloc[0]
        )


        # ------------------------------------------
        # Preprocessing
        # ------------------------------------------

        df = preprocess(df)


        # ------------------------------------------
        # Feature Extraction
        # ------------------------------------------

        feature_vector = extract_features(df)

        feature_df = pd.DataFrame(
            [feature_vector]
        )


        # ------------------------------------------
        # Ensure Correct Feature Order
        # ------------------------------------------

        feature_df = feature_df.reindex(
            columns=feature_columns,
            fill_value=0
        )


        # ------------------------------------------
        # Scaling
        # ------------------------------------------

        X = scaler.transform(
            feature_df
        )


        # ------------------------------------------
        # Isolation Forest Score
        # ------------------------------------------

        score = float(
            model.decision_function(X)[0]
        )


        # ------------------------------------------
        # Threshold Decision
        # ------------------------------------------

        margin = score - threshold

        status = (
            "NORMAL"
            if score >= threshold
            else "ANOMALY"
        )


        # ------------------------------------------
        # Display Result
        # ------------------------------------------

        print("\n================================================")

        print(
            f"Time         : {time.strftime('%H:%M:%S')}"
        )

        print(
            f"Status       : {status}"
        )

        print(
            f"Score        : {score:.6f}"
        )

        print(
            f"Threshold    : {threshold:.6f}"
        )

        print(
            f"Margin       : {margin:.6f}"
        )

        print(
            f"Temperature  : {df['temperature'].iloc[-1]:.2f} °C"
        )

        print(
            f"Samples      : {len(df)}"
        )

        print(
            f"Features     : {len(feature_vector)}"
        )

        print("================================================")


    except KeyboardInterrupt:

        print("\nStopping Live Prediction...")

        ser.close()

        break


    except Exception as e:

        print(f"\nError : {e}")

        time.sleep(1)