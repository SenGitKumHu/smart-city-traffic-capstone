# ==========================================================
# TASK 4 - ADVANCED AI TECHNIQUE
# MLflow Experiment Tracking
# Random Forest Traffic Prediction
# ==========================================================

import logging
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================================
# LOGGING
# ==========================================================
logger = logging.getLogger("AI_ML_Flow")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler("task4_mlflow.log"),
        logging.StreamHandler()
    ]
)

# ==========================================================
# LOAD DATA
# ==========================================================

DATA_FILE = "traffic_cleaned.csv"

logger.info("Loading dataset")

df = pd.read_csv(DATA_FILE)

logger.info(
    "Dataset loaded successfully (%d rows, %d columns)",
    df.shape[0],
    df.shape[1]
)

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

logger.info("Creating features")

df["date_time"] = pd.to_datetime(df["date_time"])

df["hour"] = df["date_time"].dt.hour
df["day_of_week"] = df["date_time"].dt.dayofweek
df["month"] = df["date_time"].dt.month

df["is_weekend"] = (
    df["day_of_week"].isin([5, 6])
).astype(int)

df["is_holiday"] = (
    df["holiday"] != "None"
).astype(int)

# Cyclical Encoding

df["hour_sin"] = np.sin(
    2 * np.pi * df["hour"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["hour"] / 24
)

df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_week"] / 7
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_week"] / 7
)

# Weather Encoding

encoder = LabelEncoder()

df["weather_encoded"] = encoder.fit_transform(
    df["weather_main"]
)

logger.info("Feature engineering completed")

# ==========================================================
# FEATURE SET
# ==========================================================

features = [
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
]

X = df[features]

y = df["traffic_volume"]

# ==========================================================
# SPLIT DATA
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

logger.info(
    "Train=%d Test=%d",
    len(X_train),
    len(X_test)
)

# ==========================================================
# MLFLOW SETUP
# ==========================================================

mlflow.set_experiment(
    "Traffic_Demand_Prediction"
)

logger.info(
    "MLflow experiment started"
)

# ==========================================================
# RUN EXPERIMENT
# ==========================================================

with mlflow.start_run():

    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    logger.info(
        "Training Random Forest"
    )

    rf.fit(
        X_train,
        y_train
    )

    predictions = rf.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    logger.info(
        "Model evaluation complete"
    )

    # --------------------------------------
    # Log Parameters
    # --------------------------------------

    mlflow.log_param(
        "model_type",
        "RandomForestRegressor"
    )

    mlflow.log_param(
        "n_estimators",
        100
    )

    mlflow.log_param(
        "test_size",
        0.2
    )

    # --------------------------------------
    # Log Metrics
    # --------------------------------------

    mlflow.log_metric(
        "MAE",
        mae
    )

    mlflow.log_metric(
        "R2",
        r2
    )

    # --------------------------------------
    # Save Model
    # --------------------------------------

    joblib.dump(
        rf,
        "traffic_rf.pkl"
    )

    logger.info(
        "Model saved as traffic_rf.pkl"
    )

    mlflow.sklearn.log_model(
        rf,
        name="traffic_rf_model",
        serialization_format="pickle"
    )
    
    logger.info(
        "Model logged to MLflow"
    )

# ==========================================================
# USER OUTPUT
# ==========================================================

print("\n===== TASK 4 RESULTS =====")
print(f"MAE : {mae:.2f}")
print(f"R²  : {r2:.4f}")
print("\nExperiment logged to MLflow")
print("Model saved as traffic_rf.pkl")