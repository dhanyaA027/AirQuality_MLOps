import json
import pandas as pd
from pathlib import Path


RAW_FOLDER = Path("data/raw")
STAGING_FOLDER = Path("data/staging")


def find_latest_raw_file():
    files = list(RAW_FOLDER.glob("pm25_measurements_*.json"))

    if not files:
        raise FileNotFoundError("No raw PM2.5 file found.")

    return max(files, key=lambda file: file.stat().st_mtime)


def transform_data():

    raw_file = find_latest_raw_file()

    print(f"Reading raw file: {raw_file}")

    with open(raw_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    records = data.get("results", [])

    print(f"Raw records found: {len(records)}")

    rows = []

    for record in records:

        rows.append({
            "location_id": record.get("locationsId"),
            "sensor_id": record.get("sensorsId"),
            "parameter": "pm25",
            "value": record.get("value"),
            "unit": "µg/m³",
            "timestamp_utc": record.get("datetime", {}).get("utc"),
            "timestamp_local": record.get("datetime", {}).get("local"),
            "latitude": record.get("coordinates", {}).get("latitude"),
            "longitude": record.get("coordinates", {}).get("longitude")
        })

    df = pd.DataFrame(rows)

    STAGING_FOLDER.mkdir(parents=True, exist_ok=True)

    output_file = STAGING_FOLDER / "pm25_staging.csv"

    df.to_csv(output_file, index=False)

    print(f"Staging data saved to: {output_file}")
    print(f"Staging rows: {len(df)}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head())


if __name__ == "__main__":
    transform_data()