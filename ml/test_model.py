from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_FILE = BASE_DIR / "ml" / "healthy_features_windowed_clean.csv"

MODEL_FILE = BASE_DIR / "ml" / "isolation_forest.pkl"

SCALER_FILE = BASE_DIR / "ml" / "scaler.pkl"

FEATURE_COLUMNS_FILE = BASE_DIR / "ml" / "feature_columns.pkl"


def main():

    print("\nLoading model...\n")

    # ------------------------------------
    # Load Model and Scaler
    # ------------------------------------

    model = joblib.load(MODEL_FILE)

    scaler = joblib.load(SCALER_FILE)

    feature_columns = joblib.load(
        FEATURE_COLUMNS_FILE
    )

    # ------------------------------------
    # Load Feature Dataset
    # ------------------------------------

    df = pd.read_csv(FEATURE_FILE)

    print(f"Dataset Samples : {len(df)}")
    print(f"Feature Count   : {len(feature_columns)}")

    # ------------------------------------
    # Prepare Features
    # ------------------------------------

    X = df[feature_columns]

    # ------------------------------------
    # Scale Features
    # ------------------------------------

    X_scaled = scaler.transform(X)

    # ------------------------------------
    # Predictions
    # ------------------------------------

    prediction = model.predict(X_scaled)

    score = model.decision_function(X_scaled)

    # ------------------------------------
    # Results
    # ------------------------------------

    result = pd.DataFrame({
        "file": df["file"],
        "window": df["window"],
        "prediction": prediction,
        "score": score
    })

    print("\n==============================")
    print("Prediction Results")
    print("==============================")

    print(result.to_string(index=False))

    # ------------------------------------
    # Summary
    # ------------------------------------

    normal = (prediction == 1).sum()

    anomaly = (prediction == -1).sum()

    print("\n==============================")
    print("Summary")
    print("==============================")

    print(f"Normal  : {normal}")
    print(f"Anomaly : {anomaly}")

    print("==============================")

    print("\nLegend")

    print(" 1  -> Normal")

    print("-1 -> Anomaly")


if __name__ == "__main__":
    main()