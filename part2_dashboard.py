
import streamlit as st
import pandas as pd
import requests
from pathlib import Path

st.set_page_config(
    page_title="PM2.5 Prediction and Monitoring",
    page_icon="🌍",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "part2_data" / "bengaluru_features.csv"
API_URL = "http://localhost:8000/predict"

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

st.title("🌍 Bengaluru PM2.5 Prediction Dashboard")
st.write(
    "Part 2: next-day PM2.5 concentration prediction, "
    "model evaluation, and data monitoring."
)

st.info(
    "This project predicts PM2.5 concentration in µg/m³. "
    "It does not calculate official AQI."
)

# API status
st.subheader("1. Prediction API")

if st.button("Check API"):
    try:
        response = requests.get(
            "http://localhost:8000/",
            timeout=5,
        )
        response.raise_for_status()
        info = response.json()
        st.success(info["message"])
        st.write("Model:", info["model"])
        st.write("Required features:", info["features_required"])
    except requests.RequestException as exc:
        st.error(
            "API is unavailable. Start the API or Docker container first."
        )
        st.caption(str(exc))

# Prediction form
st.subheader("2. Predict next-day PM2.5")
st.write(
    "Enter the latest pollutant readings and historical PM2.5 "
    "values. For a real forecast, use valid measurements."
)

defaults = {
    "pm25_ug_m3": 25.0,
    "pm10_ug_m3": 45.0,
    "no2_ppb": 12.0,
    "so2_ppb": 4.0,
    "o3_ug_m3": 30.0,
    "co_ppb": 0.532,
    "pm25_lag_1": 24.0,
    "pm25_lag_2": 22.0,
    "pm25_lag_3": 26.0,
    "pm25_lag_7": 20.0,
    "pm25_rolling_mean_3": 24.0,
    "pm25_rolling_mean_7": 23.0,
}

with st.form("prediction_form"):
    values = {}

    left, right = st.columns(2)

    for index, feature in enumerate(FEATURES):
        column = left if index % 2 == 0 else right

        with column:
            values[feature] = st.number_input(
                feature,
                min_value=0.0,
                value=defaults[feature],
                step=1.0,
            )

    submitted = st.form_submit_button("Predict next-day PM2.5")

if submitted:
    try:
        response = requests.post(
            API_URL,
            json=values,
            timeout=15,
        )
        response.raise_for_status()
        result = response.json()

        st.metric(
            "Predicted next-day PM2.5",
            f"{result['predicted_next_day_pm25_ug_m3']:.2f} "
            f"{result['unit']}",
        )
        st.write("Model:", result["model"])
        st.caption(result["note"])

    except requests.RequestException as exc:
        st.error(
            "Prediction failed. Check that the API is running "
            "and all inputs are valid."
        )
        st.caption(str(exc))

# Historical model metrics
st.subheader("3. Historical Model Evaluation")

metric_columns = st.columns(3)

with metric_columns[0]:
    st.metric("MAE", "1.603 µg/m³")

with metric_columns[1]:
    st.metric("RMSE", "2.039 µg/m³")

with metric_columns[2]:
    st.metric("R²", "0.557")

st.caption(
    "These are offline historical holdout metrics, not live "
    "prediction-error measurements."
)

# Dataset overview
st.subheader("4. Dataset and Missing-Data Check")

if DATA_FILE.exists():
    df = pd.read_csv(DATA_FILE)

    st.write("Feature dataset rows:", len(df))
    st.write("Columns:", len(df.columns))

    missing = int(df.isnull().sum().sum())
    st.metric("Missing cells in feature dataset", missing)

    st.dataframe(df.tail(10), use_container_width=True)
else:
    st.warning("Feature dataset was not found at the expected path.")

# Monitoring
st.subheader("5. Monitoring Report")

st.write(
    "Run the monitoring script in PowerShell to check for missing "
    "values, possible historical data drift, and offline model errors."
)

st.code("python .\\part2\\monitoring.py", language="powershell")

st.markdown(
    "[Open FastAPI documentation](http://localhost:8000/docs)"
)

st.divider()
st.caption(
    "Model: Linear Regression | Features: pollutant readings, "
    "PM2.5 lags and rolling averages | API: FastAPI | "
    "Deployment: Docker"
)
