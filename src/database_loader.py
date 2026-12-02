import pandas as pd
import psycopg2
from pathlib import Path


CLEANED_FILE = Path("data/cleaned/pm25_cleaned.csv")


DB_CONFIG = {
    "host": "localhost",
    "database": "air_quality_mlops",
    "user": "postgres",
    "password": "dhanya@2005",
    "port": "5432"
}


def load_to_database():

    print("\n========== Loading data into PostgreSQL ==========\n")

    df = pd.read_csv(CLEANED_FILE)

    print(f"Cleaned records found: {len(df)}")

    connection = psycopg2.connect(**DB_CONFIG)
    cursor = connection.cursor()

    check_query = """
        SELECT 1
        FROM pm25_measurements
        WHERE location_id = %s
          AND sensor_id = %s
          AND timestamp_utc = %s
          AND value = %s
        LIMIT 1
    """

    insert_query = """
        INSERT INTO pm25_measurements
        (
            location_id,
            sensor_id,
            parameter,
            value,
            unit,
            timestamp_utc,
            timestamp_local,
            latitude,
            longitude
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    inserted = 0
    skipped = 0

    for _, row in df.iterrows():

        cursor.execute(
            check_query,
            (
                row["location_id"],
                row["sensor_id"],
                row["timestamp_utc"],
                row["value"]
            )
        )

        exists = cursor.fetchone()

        if exists:
            skipped += 1
            continue

        cursor.execute(
            insert_query,
            (
                row["location_id"],
                row["sensor_id"],
                row["parameter"],
                row["value"],
                row["unit"],
                row["timestamp_utc"],
                row["timestamp_local"],
                row["latitude"],
                row["longitude"]
            )
        )

        inserted += 1

    connection.commit()

    cursor.close()
    connection.close()

    print(f"New records inserted: {inserted}")
    print(f"Duplicate records skipped: {skipped}")

    print("\n========== Database loading completed ==========\n")


if __name__ == "__main__":
    load_to_database()