from pathlib import Path

import pandas as pd


# Locate project files
ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "part2_data" / "bengaluru_daily_pollutants.csv"
)

OUTPUT_FILE = (
    ROOT / "part2_data" / "bengaluru_features.csv"
)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create lag and rolling features for daily PM2.5 data.

    Missing calendar dates are inserted first so lag and
    rolling calculations do not treat non-consecutive
    observations as consecutive days.
    """

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    df = (
        df.sort_values("date")
        .drop_duplicates(subset="date")
        .set_index("date")
    )

    # Create a continuous daily timeline.
    # Missing pollutant readings remain NaN.
    df = df.asfreq("D")

    # Features from previous days only.
    df["pm25_lag_1"] = df["pm25_ug_m3"].shift(1)
    df["pm25_lag_2"] = df["pm25_ug_m3"].shift(2)
    df["pm25_lag_3"] = df["pm25_ug_m3"].shift(3)
    df["pm25_lag_7"] = df["pm25_ug_m3"].shift(7)

    # Rolling averages use previous days only.
    previous_pm25 = df["pm25_ug_m3"].shift(1)

    df["pm25_rolling_mean_3"] = (
        previous_pm25.rolling(window=3, min_periods=3).mean()
    )

    df["pm25_rolling_mean_7"] = (
        previous_pm25.rolling(window=7, min_periods=7).mean()
    )

    # Target: PM2.5 on the next calendar day.
    df["next_day_pm25_ug_m3"] = (
        df["pm25_ug_m3"].shift(-1)
    )

    # Keep rows with all required features and target available.
    required_columns = [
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
        "next_day_pm25_ug_m3",
    ]

    result = df.dropna(subset=required_columns).reset_index()

    return result


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    daily_data = pd.read_csv(INPUT_FILE)
    feature_data = create_features(daily_data)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    feature_data.to_csv(OUTPUT_FILE, index=False)

    print("Feature pipeline completed successfully.")
    print("Input rows:", len(daily_data))
    print("Output rows:", len(feature_data))
    print("Output file:", OUTPUT_FILE)
    print("\nCreated features:")
    print(
        "pm25_lag_1, pm25_lag_2, pm25_lag_3, pm25_lag_7,"
    )
    print("pm25_rolling_mean_3, pm25_rolling_mean_7")
    print("\nFirst five rows:")
    print(feature_data.head().to_string(index=False))


if __name__ == "__main__":
    main()