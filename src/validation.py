import pandas as pd
from pathlib import Path


STAGING_FILE = Path("data/staging/pm25_staging.csv")
CLEANED_FOLDER = Path("data/cleaned")
REJECTED_FOLDER = Path("data/rejected")


def validate_data():

    print("Reading staging data...")

    df = pd.read_csv(STAGING_FILE)

    print(f"Initial rows: {len(df)}")

    # Convert timestamp
    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        errors="coerce",
        utc=True
    )

    # Convert pollutant value to numeric
    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    # Data quality checks
    invalid_mask = (
        df["timestamp_utc"].isna()
        | df["value"].isna()
        | (df["value"] < 0)
        | (df["value"] > 500)
        | (df["parameter"] != "pm25")
    )

    rejected = df[invalid_mask].copy()
    cleaned = df[~invalid_mask].copy()

    # Remove duplicates
    before_duplicates = len(cleaned)

    cleaned = cleaned.drop_duplicates()

    duplicates_removed = (
        before_duplicates - len(cleaned)
    )

    # Create folders
    CLEANED_FOLDER.mkdir(parents=True, exist_ok=True)
    REJECTED_FOLDER.mkdir(parents=True, exist_ok=True)

    # Save cleaned data
    cleaned_file = CLEANED_FOLDER / "pm25_cleaned.csv"
    cleaned.to_csv(cleaned_file, index=False)

    # Save rejected records
    rejected_file = REJECTED_FOLDER / "rejected_records.csv"
    rejected.to_csv(rejected_file, index=False)

    print("\nValidation completed.")
    print(f"Valid records: {len(cleaned)}")
    print(f"Rejected records: {len(rejected)}")
    print(f"Duplicates removed: {duplicates_removed}")

    print(f"\nCleaned data: {cleaned_file}")
    print(f"Rejected data: {rejected_file}")


if __name__ == "__main__":
    validate_data()