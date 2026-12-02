
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "part2_data" / "bengaluru_features.csv"
MODEL_DIR = ROOT / "part2" / "models"
MODEL_FILE = MODEL_DIR / "best_pm25_model.joblib"

FEATURES = [
    "pm25_ug_m3",
    "pm10_ug_m3",
    "no2_ppb",
    "so2_ppb",
    "o3_ug_m3",
    "co_ppb",
    "pm25_lag_1",
    "pm25_lag_2",
    "pm25_lag_3",
    "pm25_lag_7",
    "pm25_rolling_mean_3",
    "pm25_rolling_mean_7",
]

TARGET = "next_day_pm25_ug_m3"


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)

    # Keep the same chronological 80:20 training split.
    split_index = int(len(df) * 0.8)
    X_train = df[FEATURES].iloc[:split_index]
    y_train = df[TARGET].iloc[:split_index]

    # Train the selected model on the training portion only.
    model = LinearRegression()
    model.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "target": TARGET,
            "model_name": "Linear Regression With Features",
        },
        MODEL_FILE,
    )

    print("Best model saved successfully!")
    print("Model file:", MODEL_FILE)
    print("Training examples:", len(X_train))
    print("Features:", len(FEATURES))


if __name__ == "__main__":
    main()
