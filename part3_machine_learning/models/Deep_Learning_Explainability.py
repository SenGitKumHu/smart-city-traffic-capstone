# ==========================================================
# TASK 3
# Deep Learning with Explainability
# Neural Network + SHAP
# ==========================================================

import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# ==========================================================
# LOGGING CONFIGURATION
# ==========================================================
logger = logging.getLogger("DeepLearn")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler("task3_deep_learning.log"),
        logging.StreamHandler()
    ]
)


# ==========================================================
# LOAD DATA
# ==========================================================

DATA_FILE = r"traffic_cleaned.csv"

logger.info("Loading cleaned traffic dataset")

df = pd.read_csv(DATA_FILE)

logger.info(
    "Dataset loaded successfully (%d rows, %d columns)",
    df.shape[0],
    df.shape[1]
)

# ==========================================================
# CHECK FOR MISSING VALUES
# ==========================================================

rows_before = len(df)

df = df.dropna()

rows_removed = rows_before - len(df)

if rows_removed > 0:
    logger.warning(
        "%d rows removed because of missing values",
        rows_removed
    )

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

logger.info("Creating engineered features")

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

# ==========================================================
# CYCLICAL FEATURES
# ==========================================================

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

logger.info("Cyclical features created")

# ==========================================================
# WEATHER ENCODING
# ==========================================================

encoder = LabelEncoder()

df["weather_encoded"] = encoder.fit_transform(
    df["weather_main"]
)

logger.info("Weather encoding completed")

# ==========================================================
# MODEL FEATURES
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
    "Train/test split completed (train=%d, test=%d)",
    len(X_train),
    len(X_test)
)

# ==========================================================
# SCALE FEATURES
# ==========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logger.info("Feature scaling completed")

# ==========================================================
# NEURAL NETWORK
# ==========================================================

logger.info("Building Neural Network")

model = Sequential([
    Dense(64, activation="relu",
          input_shape=(X_train_scaled.shape[1],)),
    Dense(32, activation="relu"),
    Dense(16, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

logger.info("Starting model training")

model.fit(
    X_train_scaled,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

logger.info("Neural Network training completed")

# ==========================================================
# EVALUATE MODEL
# ==========================================================

predictions = model.predict(X_test_scaled)

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

logger.info(
    "Neural Network evaluation complete. MAE=%.2f R2=%.4f",
    mae,
    r2
)

# ==========================================================
# RANDOM FOREST FOR SHAP
# ==========================================================

logger.info("Training Random Forest for SHAP explainability")

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(
    X_train,
    y_train
)

logger.info("Random Forest model trained")

# ==========================================================
# SHAP EXPLAINABILITY
# ==========================================================

logger.info("Generating SHAP explanations")

sample_size = min(200, len(X_test))

X_sample = X_test.sample(
    sample_size,
    random_state=42
)

explainer = shap.TreeExplainer(rf)

shap_values = explainer.shap_values(X_sample)

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)

plt.tight_layout()

plt.savefig(
    "shap_summary.png",
    bbox_inches="tight"
)

logger.info(
    "SHAP summary plot saved as shap_summary.png"
)

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    "feature_importance.csv",
    index=False
)

logger.info(
    "Feature importance saved to feature_importance.csv"
)

# ==========================================================
# USER OUTPUT
# ==========================================================

print("\n===== TASK 3 RESULTS =====")
print(f"Neural Network MAE : {mae:.2f}")
print(f"Neural Network R²  : {r2:.4f}")
print("SHAP file          : shap_summary.png")
print("Feature Importance : feature_importance.csv")