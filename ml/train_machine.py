
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from analysis.features import extract_features
from analysis.preprocessing import preprocess


BASE_DIR = Path(__file__).resolve().parent.parent
REGISTRY_FILE = BASE_DIR / "config" / "machines.json"
DATA_ROOT = BASE_DIR / "data" / "machines"

WINDOW_SECONDS = 2.0
MIN_WINDOW_SAMPLES = 100
MIN_TRAINING_WINDOWS = 20

REQUIRED_COLUMNS = [
    "timestamp",
    "ax",
    "ay",
    "az",
    "temperature",
]

ARTIFACT_FILES = [
    "isolation_forest.pkl",
    "scaler.pkl",
    "feature_columns.pkl",
    "threshold.pkl",
]


class TrainingError(Exception):
    """Raised when machine training cannot safely complete."""


def load_registry():
    try:
        with REGISTRY_FILE.open("r", encoding="utf-8") as file:
            registry = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingError(
            f"Could not read the machine registry: {exc}"
        ) from exc

    if not isinstance(registry.get("machines"), list):
        raise TrainingError("The machine registry has an invalid format.")

    return registry


def save_registry(registry):
    temporary_file = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=REGISTRY_FILE.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_file = Path(file.name)
            json.dump(registry, file, indent=2)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_file, REGISTRY_FILE)

    except OSError as exc:
        if temporary_file and temporary_file.exists():
            temporary_file.unlink(missing_ok=True)
        raise TrainingError(
            f"Could not update the machine registry: {exc}"
        ) from exc


def load_valid_recording(path):
    """Load a recording and discard invalid rows, preserving raw files."""

    try:
        df = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"Skipping unreadable file {path.name}: {exc}")
        return pd.DataFrame(columns=REQUIRED_COLUMNS), 0

    if not set(REQUIRED_COLUMNS).issubset(df.columns):
        print(f"Skipping {path.name}: required columns are missing.")
        return pd.DataFrame(columns=REQUIRED_COLUMNS), 0

    df = df[REQUIRED_COLUMNS].copy()
    original_count = len(df)

    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=REQUIRED_COLUMNS)

    # Reject physically implausible sensor readings, not ordinary
    # vibration spikes within the sensor's configured measurement range.
    valid = (
        df["ax"].abs().le(2.5)
        & df["ay"].abs().le(2.5)
        & df["az"].abs().le(2.5)
        & df["temperature"].between(-40, 125)
        & df["timestamp"].ge(0)
    )
    df = df.loc[valid].copy()

    # Sort timestamps and keep only one reading per timestamp.
    df = df.sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"], keep="first")

    # A window must have increasing time values.
    df = df.reset_index(drop=True)

    discarded = original_count - len(df)

    if discarded:
        print(
            f"{path.name}: discarded {discarded} invalid or duplicate rows."
        )

    return df, discarded


def build_feature_dataset(machine_id):
    recording_dir = DATA_ROOT / machine_id

    if not recording_dir.is_dir():
        raise TrainingError(
            f"No recording directory exists for this machine:\n"
            f"{recording_dir}"
        )

    files = sorted(recording_dir.glob("*.csv"))

    if not files:
        raise TrainingError(
            "No CSV recordings found. Record sensor data first."
        )

    feature_rows = []
    valid_files = 0
    invalid_rows_total = 0

    for path in files:
        df, discarded = load_valid_recording(path)
        invalid_rows_total += discarded

        if len(df) < MIN_WINDOW_SAMPLES:
            print(f"Skipping {path.name}: too few valid samples.")
            continue

        valid_files += 1

        # Use elapsed time relative to the first valid sample.
        elapsed = df["timestamp"] - df["timestamp"].iloc[0]
        df["_window_id"] = np.floor(
            elapsed / WINDOW_SECONDS
        ).astype(int)

        # Exclude the final incomplete window.
        complete_duration = (
            elapsed.max() - elapsed.min()
        )

        complete_window_count = int(
            math.floor(complete_duration / WINDOW_SECONDS)
        )

        for window_id in range(complete_window_count):
            window = df.loc[
                df["_window_id"] == window_id,
                REQUIRED_COLUMNS,
            ].copy()

            if len(window) < MIN_WINDOW_SAMPLES:
                continue

            try:
                processed = preprocess(window)
                features = extract_features(processed)

                values = np.asarray(
                    list(features.values()),
                    dtype=float,
                )

                if not np.isfinite(values).all():
                    print(
                        f"Skipping invalid feature window "
                        f"in {path.name}, window {window_id + 1}."
                    )
                    continue

                feature_rows.append({
                    **features,
                    "file": path.name,
                    "window": window_id + 1,
                })

            except (ValueError, KeyError, ZeroDivisionError) as exc:
                print(
                    f"Skipping unusable window in {path.name}: {exc}"
                )

    if valid_files == 0:
        raise TrainingError(
            "No usable recordings were found. Check the CSV data."
        )

    dataset = pd.DataFrame(feature_rows)

    if dataset.empty:
        raise TrainingError(
            "No valid two-second feature windows could be created."
        )

    metadata_columns = ["file", "window"]
    feature_columns = [
        column for column in dataset.columns
        if column not in metadata_columns
    ]

    dataset = dataset[
        metadata_columns + feature_columns
    ]

    if len(feature_columns) != 30:
        raise TrainingError(
            f"Expected 30 features, but extracted "
            f"{len(feature_columns)}. Check analysis/features.py."
        )

    if len(dataset) < MIN_TRAINING_WINDOWS:
        raise TrainingError(
            f"Only {len(dataset)} valid windows were created. "
            f"At least {MIN_TRAINING_WINDOWS} are required. "
            "Record more data before training."
        )

    X = dataset[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    if X.isna().any().any():
        raise TrainingError(
            "Feature data contains missing values after extraction."
        )

    if X.nunique(dropna=False).le(1).all():
        raise TrainingError(
            "All extracted features are constant. "
            "Check the sensor data before training."
        )

    print(f"\nRecordings examined: {len(files)}")
    print(f"Recordings usable: {valid_files}")
    print(f"Invalid/duplicate rows discarded: {invalid_rows_total}")
    print(f"Valid feature windows: {len(dataset)}")
    print(f"Features per window: {len(feature_columns)}")

    return X, feature_columns


def train_machine(machine_id):
    registry = load_registry()

    machine = next(
        (
            item for item in registry["machines"]
            if item.get("id") == machine_id
        ),
        None,
    )

    if machine is None:
        raise TrainingError(
            f"Machine ID '{machine_id}' is not registered."
        )

    model_dir = (BASE_DIR / machine["model_dir"]).resolve()

    # Prevent a malformed registry entry from writing outside the project.
    if not model_dir.is_relative_to(BASE_DIR.resolve()):
        raise TrainingError("Invalid model directory in machine registry.")

    print(f"\nTraining model for: {machine['name']}")
    print(f"Machine ID: {machine_id}")

    X, feature_columns = build_feature_dataset(machine_id)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        bootstrap=False,
        max_samples="auto",
        n_jobs=-1,
    )
    model.fit(X_scaled)

    scores = model.decision_function(X_scaled)
    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores))
    threshold = mean_score - 0.5 * std_score

    if not np.isfinite(threshold):
        raise TrainingError("Threshold calibration produced an invalid value.")

    model_dir.parent.mkdir(parents=True, exist_ok=True)

    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{model_dir.name}_training_",
            dir=model_dir.parent,
        )
    )

    try:
        joblib.dump(model, staging_dir / "isolation_forest.pkl")
        joblib.dump(scaler, staging_dir / "scaler.pkl")
        joblib.dump(feature_columns, staging_dir / "feature_columns.pkl")
        joblib.dump(threshold, staging_dir / "threshold.pkl")

        # Verify every staged artifact can be read before installing it.
        for filename in ARTIFACT_FILES:
            artifact = staging_dir / filename

            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise TrainingError(
                    f"Model artifact was not saved correctly: {filename}"
                )

            joblib.load(artifact)

        model_dir.mkdir(parents=True, exist_ok=True)

        for filename in ARTIFACT_FILES:
            os.replace(
                staging_dir / filename,
                model_dir / filename,
            )

    except Exception as exc:
        if isinstance(exc, TrainingError):
            raise

        raise TrainingError(
            f"Training artifacts could not be saved: {exc}"
        ) from exc

    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    # Mark trained only after all four artifacts are installed.
    registry = load_registry()
    machine = next(
        (
            item for item in registry["machines"]
            if item.get("id") == machine_id
        ),
        None,
    )

    if machine is None:
        raise TrainingError(
            "Model files were saved, but the machine was removed "
            "from the registry before its status could be updated."
        )

    machine["status"] = "trained"
    save_registry(registry)

    print("\nTraining completed.")
    print(f"Training windows: {len(X)}")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Mean training score: {mean_score:.6f}")
    print(f"Score standard deviation: {std_score:.6f}")
    print(f"Calibrated threshold: {threshold:.6f}")
    print(f"Model directory: {model_dir}")

    return {
        "machine_id": machine_id,
        "windows": len(X),
        "features": len(feature_columns),
        "threshold": threshold,
        "model_dir": str(model_dir),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train a separate predictive-maintenance model."
    )
    parser.add_argument(
        "machine_id",
        help="Exact registered machine ID from config/machines.json",
    )
    args = parser.parse_args()

    try:
        train_machine(args.machine_id)
    except TrainingError as exc:
        print(f"\nTRAINING STOPPED: {exc}")
        raise SystemExit(1)
