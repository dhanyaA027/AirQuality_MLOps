
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "part2_data"
MODEL_FILE = ROOT / "part2" / "models" / "best_pm25_model.joblib"

DAILY_FILE = DATA_DIR / "bengaluru_daily_pollutants.csv"
FEATURES_FILE = DATA_DIR / "bengaluru_features.csv"

POLLUTANTS = [
    "pm25_ug_m3",
    "pm10_ug_m3",
    "no2_ppb",
    "so2_ppb",
    "o3_ug_m3",
    "co_ppb",
]


def check_missing_data(df, name):
    print(f"\n--- Missing Data: {name} ---")
    missing = df.isnull().sum()
    print(missing.to_string())
    print(f"Total missing cells: {int(missing.sum())}")


def check_drift(df):
    print("\n--- Historical Data Drift Check ---")
    print("Comparing the older 80% with the newer 20% of records.")

    split = int(len(df) * 0.8)
    reference = df.iloc[:split]
    recent = df.iloc[split:]

    if reference.empty or recent.empty:
        print("Not enough rows to compare.")
        return

    for column in POLLUTANTS:
        old = reference[column].dropna()
        new = recent[column].dropna()

        if old.empty or new.empty:
            print(f"{column}: insufficient data")
            continue

        old_mean = old.mean()
        new_mean = new.mean()
        old_std = old.std()

        if pd.isna(old_std) or old_std == 0:
            shift = 0.0 if np.isclose(old_mean, new_mean) else float("inf")
        else:
            shift = abs(new_mean - old_mean) / old_std

        status = "POSSIBLE DRIFT" if shift > 0.2 else "No large shift detected"

        print(
            f"{column}: older mean={old_mean:.2f}, "
            f"recent mean={new_mean:.2f}, "
            f"standardized shift={shift:.2f} -> {status}"
        )

    print(
        "Note: This is a simple screening check, not proof of "
        "statistical or operational data drift."
    )


def check_prediction_errors():
    print("\n--- Offline Prediction Error Check ---")

    if not MODEL_FILE.exists():
        print(f"Model file not found: {MODEL_FILE}")
        return

    if not FEATURES_FILE.exists():
        print(f"Feature dataset not found: {FEATURES_FILE}")
        return

    saved_model = joblib.load(MODEL_FILE)
    model = saved_model["model"]
    features = saved_model["features"]

    df = pd.read_csv(FEATURES_FILE)
    target = "next_day_pm25_ug_m3"

    required = features + [target]
    missing_columns = [c for c in required if c not in df.columns]

    if missing_columns:
        print(f"Missing required columns: {missing_columns}")
        return

    df = df.dropna(subset=required).reset_index(drop=True)
    split = int(len(df) * 0.8)

    # Evaluate on the later chronological holdout rows.
    test = df.iloc[split:]

    if test.empty:
        print("Not enough rows for a holdout evaluation.")
        return

    predictions = model.predict(test[features])
    actual = test[target]

    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    r2 = r2_score(actual, predictions) if len(test) >= 2 else float("nan")

    print(f"Holdout rows: {len(test)}")
    print(f"MAE:  {mae:.3f} µg/m³")
    print(f"RMSE: {rmse:.3f} µg/m³")
    print(f"R²:   {r2:.3f}")
    print(
        "These are offline historical evaluation metrics, "
        "not live production prediction errors."
    )


def main():
    print("=== Bengaluru PM2.5 Monitoring Report ===")

    if not DAILY_FILE.exists():
        print(f"Dataset not found: {DAILY_FILE}")
        return

    daily = pd.read_csv(DAILY_FILE)

    check_missing_data(daily, "Daily Pollutants")
    check_drift(daily)

    if FEATURES_FILE.exists():
        features_df = pd.read_csv(FEATURES_FILE)
        check_missing_data(features_df, "Engineered Features")

    check_prediction_errors()

    print("\n=== Monitoring Check Complete ===")


if __name__ == "__main__":
    main()
