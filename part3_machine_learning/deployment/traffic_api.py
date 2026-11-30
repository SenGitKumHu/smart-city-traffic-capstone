from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load(
    "traffic_rf.pkl"
)

@app.get("/")
def home():

    return {
        "message":
        "Traffic Prediction API Running"
    }

@app.post("/predict")
def predict(
    temp: float,
    rain_1h: float,
    snow_1h: float,
    clouds_all: float,
    weather_encoded: int,
    hour_sin: float,
    hour_cos: float,
    day_sin: float,
    day_cos: float,
    month: int,
    is_holiday: int,
    is_weekend: int
):

    X = pd.DataFrame([[
        temp,
        rain_1h,
        snow_1h,
        clouds_all,
        weather_encoded,
        hour_sin,
        hour_cos,
        day_sin,
        day_cos,
        month,
        is_holiday,
        is_weekend
    ]],
    columns=[
        "temp",
        "rain_1h",
        "snow_1h",
        "clouds_all",
        "weather_encoded",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "month",
        "is_holiday",
        "is_weekend"
    ])

    prediction = model.predict(X)

    return {
        "predicted_traffic_volume":
        float(prediction[0])
    }