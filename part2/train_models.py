from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "part2_data" / "bengaluru_features.csv"
TRACKING_DB = ROOT / "part2" / "mlflow.db"

TRACKING_DB.parent.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri("sqlite:///" + TRACKING_DB.as_posix())
mlflow.set_experiment("Bengaluru_PM25_Feature_Models")


# Features used for prediction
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
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}. "
            "Run python part2/feature_pipeline.py first."
        )

    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    missing = [
        col for col in FEATURES + [TARGET]
        if col not in df.columns
    ]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)

    X = df[FEATURES]
    y = df[TARGET]

    # Chronological 80:20 split
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print("=" * 55)
    print("PM2.5 FORECASTING WITH LAG AND ROLLING FEATURES")
    print("=" * 55)
    print("Total examples:", len(df))
    print("Number of features:", len(FEATURES))
    print("Training examples:", len(X_train))
    print("Testing examples:", len(X_test))

    models = {
        "Linear Regression With Features": LinearRegression(),
        "Random Forest With Features": RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []

    for model_name, model in models.items():
        print("\nTraining:", model_name)

        with mlflow.start_run(run_name=model_name):
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            mae = mean_absolute_error(y_test, predictions)
            mse = mean_squared_error(y_test, predictions)
            rmse = mse ** 0.5
            r2 = r2_score(y_test, predictions)

            mlflow.log_param("model_type", model_name)
            mlflow.log_param("dataset", DATA_FILE.name)
            mlflow.log_param("number_of_features", len(FEATURES))
            mlflow.log_param("training_examples", len(X_train))
            mlflow.log_param("testing_examples", len(X_test))
            mlflow.log_param("split_method", "chronological_80_20")

            if isinstance(model, RandomForestRegressor):
                mlflow.log_param("n_estimators", 100)
                mlflow.log_param("max_depth", 10)

            mlflow.log_metric("MAE", mae)
            mlflow.log_metric("RMSE", rmse)
            mlflow.log_metric("R2", r2)

            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                serialization_format="pickle",
            )

            print(f"MAE:  {mae:.3f}")
            print(f"RMSE: {rmse:.3f}")
            print(f"R2:   {r2:.3f}")

            results.append({
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            })

    results_df = pd.DataFrame(results).sort_values("RMSE")

    print("\n" + "=" * 55)
    print("MODEL COMPARISON")
    print("=" * 55)
    print(results_df.to_string(index=False))

    best = results_df.iloc[0]
    print("\nBest model by test RMSE:", best["Model"])
    print(f"Best test RMSE: {best['RMSE']:.3f}")
    print("MLflow experiment: Bengaluru_PM25_Feature_Models")
    print("MLflow database:", TRACKING_DB)
    print("\nTraining and MLflow logging completed successfully.")


if __name__ == "__main__":
    main()