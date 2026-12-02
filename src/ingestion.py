import requests
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAQ_API_KEY")

API_URL = "https://api.openaq.org/v3/parameters/2/latest"


def fetch_measurements():

    if not API_KEY:
        raise Exception("OPENAQ_API_KEY not found in .env file")

    headers = {
        "X-API-Key": API_KEY
    }

    params = {
        "limit": 1000,
        "page": 1
    }

    print("Starting air-quality measurement extraction...")

    response = requests.get(
        API_URL,
        headers=headers,
        params=params,
        timeout=30
    )

    if response.status_code != 200:
        raise Exception(
            f"API request failed: {response.status_code}\n"
            f"{response.text}"
        )

    data = response.json()

    print("Measurement data received successfully.")
    print(f"Number of records: {len(data.get('results', []))}")

    return data


def save_raw_data(data):

    raw_folder = Path("data/raw")
    raw_folder.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    file_path = raw_folder / f"pm25_measurements_{timestamp}.json"

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    print(f"Raw measurement data saved to: {file_path}")


if __name__ == "__main__":

    try:
        data = fetch_measurements()
        save_raw_data(data)

        print("Measurement ingestion completed successfully.")

    except Exception as error:
        print(f"Data ingestion failed: {error}")
        sys.exit(1)