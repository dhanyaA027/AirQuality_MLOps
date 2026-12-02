
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Project paths
ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "part2" / "models" / "best_pm25_model.joblib"

# Load the saved model and its feature names
if not MODEL_FILE.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

saved_model = joblib.load(MODEL_FILE)
model = saved_model["model"]
FEATURES = saved_model["features"]

app = FastAPI(
    title="Bengaluru PM2.5 Prediction API",
    description="Predict next-day PM2.5 concentration using a trained Linear Regression model.",
    version="1.0.0",
)


class PM25Input(BaseModel):
    pm25_ug_m3: float = Field(ge=0)
    pm10_ug_m3: float = Field(ge=0)
    no2_ppb: float = Field(ge=0)
    so2_ppb: float = Field(ge=0)
    o3_ug_m3: float = Field(ge=0)
    co_ppb: float = Field(ge=0)
    pm25_lag_1: float = Field(ge=0)
    pm25_lag_2: float = Field(ge=0)
    pm25_lag_3: float = Field(ge=0)
    pm25_lag_7: float = Field(ge=0)
    pm25_rolling_mean_3: float = Field(ge=0)
    pm25_rolling_mean_7: float = Field(ge=0)


@app.get("/")
def home():
    return {
        "message": "Bengaluru PM2.5 Prediction API is running",
        "model": saved_model["model_name"],
        "features_required": len(FEATURES),
        "docs": "/docs",
    }


@app.post("/predict")
def predict(data: PM25Input):
    try:
        input_df = pd.DataFrame(
            [[getattr(data, feature) for feature in FEATURES]],
            columns=FEATURES,
        )

        prediction = float(model.predict(input_df)[0])

        return {
            "predicted_next_day_pm25_ug_m3": round(max(0.0, prediction), 2),
            "unit": "µg/m³",
            "model": saved_model["model_name"],
            "note": "This predicts PM2.5 concentration, not official AQI.",
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        ) from exc
