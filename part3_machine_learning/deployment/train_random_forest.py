# ==========================================================
# TASK 6 - TRAIN RANDOM FOREST MODEL
# SAVE MODEL FOR FASTAPI DEPLOYMENT
# ==========================================================

import logging
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================================
# LOGGING
# ==========================================================
logger = logging.getLogger("Trn RndFrstMdl")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler("random_forest_training.log"),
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

# ----------------------------------------------------------
# CYCLICAL ENCODING
# ----------------------------------------------------------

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

# ----------------------------------------------------------
# WEATHER ENCODING
# ----------------------------------------------------------

encoder = LabelEncoder()

df["weather_encoded"] = encoder.fit_transform(
    df["weather_main"]
)

logger.info("Feature engineering completed")

# ==========================================================
# FEATURES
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
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

logger.info(
    "Training rows=%d Testing rows=%d",
    len(X_train),
    len(X_test)
)

# ==========================================================
# TRAIN MODEL
# ==========================================================

logger.info("Training Random Forest Regressor")

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(
    X_train,
    y_train
)

logger.info("Model training completed")

# ==========================================================
# EVALUATION
# ==========================================================

predictions = rf.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

logger.info(
    "Model evaluation completed. MAE=%.2f R2=%.4f",
    mae,
    r2
)

# ==========================================================
# SAVE MODEL
# ==========================================================

joblib.dump(
    rf,
    "traffic_rf.pkl"
)

logger.info(
    "Model saved as traffic_rf.pkl"
)

# ==========================================================
# USER OUTPUT
# ==========================================================

print("\n===== RANDOM FOREST RESULTS =====")
print(f"MAE : {mae:.2f}")
print(f"R²  : {r2:.4f}")
print("\nModel Saved : traffic_rf.pkl")