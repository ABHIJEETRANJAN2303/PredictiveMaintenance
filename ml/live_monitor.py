
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import serial

from analysis.features import extract_features
from analysis.preprocessing import preprocess


BASE_DIR = Path(__file__).resolve().parent.parent

BAUD_RATE = 115200
WINDOW_SECONDS = 2.0
MIN_WINDOW_SAMPLES = 100


class LiveMonitorError(Exception):
    """Raised when live monitoring cannot continue safely."""


def load_machine_model(machine):
    """Load the four artifacts belonging to the selected machine."""

    model_dir = (BASE_DIR / machine["model_dir"]).resolve()

    if not model_dir.is_relative_to(BASE_DIR.resolve()):
        raise LiveMonitorError("Invalid model directory in machine registry.")

    artifact_names = {
        "model": machine["model_file"],
        "scaler": machine["scaler_file"],
        "feature_columns": machine["feature_columns_file"],
        "threshold": machine["threshold_file"],
    }

    artifacts = {}

    for key, filename in artifact_names.items():
        path = (model_dir / filename).resolve()

        if not path.is_relative_to(model_dir):
            raise LiveMonitorError("Invalid model artifact path.")

        if not path.is_file():
            raise LiveMonitorError(
                f"Missing model artifact: {path.name}"
            )

        try:
            artifacts[key] = joblib.load(path)
        except Exception as exc:
            raise LiveMonitorError(
                f"Could not load {path.name}: {exc}"
            ) from exc

    if not hasattr(artifacts["model"], "decision_function"):
        raise LiveMonitorError("The selected model cannot score anomalies.")

    if not hasattr(artifacts["scaler"], "transform"):
        raise LiveMonitorError("The selected scaler is invalid.")

    if not isinstance(artifacts["feature_columns"], list):
        raise LiveMonitorError("The saved feature-column list is invalid.")

    if len(artifacts["feature_columns"]) != 30:
        raise LiveMonitorError(
            "The model does not contain the expected 30 features."
        )

    if not math.isfinite(float(artifacts["threshold"])):
        raise LiveMonitorError("The saved threshold is invalid.")

    return artifacts


def open_sensor_connection(port, baud_rate=BAUD_RATE):
    """Open the ESP32 serial port only when monitoring starts."""

    try:
        connection = serial.Serial(
            port=port,
            baudrate=baud_rate,
            timeout=0.05,
        )
        time.sleep(2)
        connection.reset_input_buffer()
        return connection

    except (serial.SerialException, OSError) as exc:
        raise LiveMonitorError(
            f"Could not connect to the ESP32 on {port}. "
            "Check the USB connection, selected port, and whether "
            "another application is using it."
        ) from exc


def read_sensor_samples(connection, buffer, max_read_seconds=0.25):
    """Read a short batch of sensor data without blocking indefinitely."""

    deadline = time.monotonic() + max_read_seconds
    samples_added = 0
    invalid_lines = 0

    while time.monotonic() < deadline:
        try:
            raw_line = connection.readline()
        except (serial.SerialException, OSError) as exc:
            raise LiveMonitorError(
                "The ESP32 disconnected during monitoring."
            ) from exc

        if not raw_line:
            continue

        try:
            line = raw_line.decode("utf-8", errors="strict").strip()
            parts = line.split(",")

            if len(parts) != 4:
                invalid_lines += 1
                continue

            ax, ay, az, temperature = map(float, parts)

            values = [ax, ay, az, temperature]

            if not all(math.isfinite(value) for value in values):
                invalid_lines += 1
                continue

            if (
                abs(ax) > 2.5
                or abs(ay) > 2.5
                or abs(az) > 2.5
                or temperature < -40
                or temperature > 125
            ):
                invalid_lines += 1
                continue

        except (UnicodeDecodeError, ValueError):
            invalid_lines += 1
            continue

        now = time.monotonic()

        buffer.append({
            "timestamp": now,
            "ax": ax,
            "ay": ay,
            "az": az,
            "temperature": temperature,
        })

        samples_added += 1

    # Keep enough history for a rolling two-second window.
    if buffer:
        cutoff = time.monotonic() - WINDOW_SECONDS
        while buffer and buffer[0]["timestamp"] < cutoff:
            buffer.popleft()

    return {
        "samples_added": samples_added,
        "invalid_lines": invalid_lines,
    }


def predict_from_buffer(buffer, artifacts):
    """Generate one prediction from the current two-second buffer."""

    if len(buffer) < MIN_WINDOW_SAMPLES:
        return None

    df = pd.DataFrame(buffer)

    if df.empty:
        return None

    df["timestamp"] = (
        df["timestamp"] - df["timestamp"].iloc[0]
    )

    elapsed = float(df["timestamp"].iloc[-1])

    if elapsed < 0.5:
        return None

    # Remove duplicate timestamps if any were recorded.
    df = df.drop_duplicates(subset=["timestamp"])
    df = df.reset_index(drop=True)

    if len(df) < MIN_WINDOW_SAMPLES:
        return None

    try:
        processed = preprocess(df.copy())
        feature_vector = extract_features(processed)

        feature_df = pd.DataFrame([feature_vector])
        columns = artifacts["feature_columns"]

        missing = set(columns) - set(feature_df.columns)

        if missing:
            raise LiveMonitorError(
                "Feature mismatch. Missing: "
                + ", ".join(sorted(missing))
            )

        feature_df = feature_df[columns]

        values = feature_df.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise LiveMonitorError(
                "Feature extraction produced invalid values."
            )

        scaled = artifacts["scaler"].transform(feature_df)

        score = float(
            artifacts["model"].decision_function(scaled)[0]
        )

        threshold = float(artifacts["threshold"])

        if not math.isfinite(score):
            raise LiveMonitorError("Model produced an invalid anomaly score.")

        status = "NORMAL" if score >= threshold else "ANOMALY"

        return {
            "status": status,
            "score": score,
            "threshold": threshold,
            "margin": score - threshold,
            "samples": len(df),
            "temperature": float(df["temperature"].iloc[-1]),
            "ax": float(df["ax"].iloc[-1]),
            "ay": float(df["ay"].iloc[-1]),
            "az": float(df["az"].iloc[-1]),
            "updated_at": time.strftime("%H:%M:%S"),
        }

    except LiveMonitorError:
        raise

    except Exception as exc:
        raise LiveMonitorError(
            f"Prediction failed: {exc}"
        ) from exc
