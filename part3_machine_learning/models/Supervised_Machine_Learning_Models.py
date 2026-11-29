# ============================================================
# Smart City Traffic Capstone
# Task 1 - Supervised Machine Learning Models
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Regression Models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Classification Metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Regression Metrics
from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)

# ============================================================
# LOAD DATA
# ============================================================

#df = pd.read_csv("Metro_Interstate_Traffic_Volume.csv")
df = pd.read_csv("traffic_cleaned.csv")

# ============================================================
# DATE/TIME FEATURES
# ============================================================

df["date_time"] = pd.to_datetime(df["date_time"])

df["hour"] = df["date_time"].dt.hour
df["day_of_week"] = df["date_time"].dt.dayofweek
df["month"] = df["date_time"].dt.month

# Weekend Flag
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

# Holiday Flag
df["is_holiday"] = (df["holiday"] != "None").astype(int)

# ============================================================
# CYCLICAL ENCODING
# ============================================================

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

# ============================================================
# WEATHER ENCODING
# ============================================================

weather_encoder = LabelEncoder()
df["weather_encoded"] = weather_encoder.fit_transform(
    df["weather_main"]
)

# ============================================================
# LOW VISIBILITY FLAG
# ============================================================

LOW_VISIBILITY = [
    "Fog",
    "Mist",
    "Haze",
    "Smoke"
]

df["is_low_visibility"] = (
    df["weather_main"].isin(LOW_VISIBILITY)
).astype(int)

# ============================================================
# CONGESTION CATEGORY
# ============================================================

q1, q2, q3 = df["traffic_volume"].quantile(
    [0.25, 0.50, 0.75]
).values

def bucket(v):
    if v <= q1:
        return "Low"
    elif v <= q2:
        return "Medium"
    elif v <= q3:
        return "High"
    else:
        return "Severe"

df["congestion_category"] = df["traffic_volume"].apply(bucket)

# ============================================================
# PROXY ACCIDENT RISK LABEL
# ============================================================

SEVERE_WEATHER = [
    "Thunderstorm",
    "Snow",
    "Sleet",
    "Squall"
]

high_congestion = df["congestion_category"].isin(
    ["High", "Severe"]
)

risky_weather = (
    df["weather_main"].isin(SEVERE_WEATHER)
    | (df["is_low_visibility"] == 1)
)

df["high_risk"] = (
    high_congestion & risky_weather
).astype(int)

print("\nHigh Risk Distribution")
print(df["high_risk"].value_counts())

# ============================================================
# FEATURE SET
# ============================================================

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

# ============================================================
# CLASSIFICATION
# Predict High Risk
# ============================================================

X = df[features]
y = df["high_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ------------------------------------------------------------
# Logistic Regression
# ------------------------------------------------------------

log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)
log_prob = log_model.predict_proba(X_test)[:, 1]

print("\n==============================")
print("LOGISTIC REGRESSION")
print("==============================")

print("Accuracy:",
      accuracy_score(y_test, log_pred))

print("Precision:",
      precision_score(y_test, log_pred))

print("Recall:",
      recall_score(y_test, log_pred))

print("F1 Score:",
      f1_score(y_test, log_pred))

print("ROC AUC:",
      roc_auc_score(y_test, log_prob))

# ------------------------------------------------------------
# Random Forest Classifier
# ------------------------------------------------------------

rf_classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_classifier.fit(X_train, y_train)

rf_pred = rf_classifier.predict(X_test)
rf_prob = rf_classifier.predict_proba(X_test)[:, 1]

print("\n==============================")
print("RANDOM FOREST CLASSIFIER")
print("==============================")

print("Accuracy:",
      accuracy_score(y_test, rf_pred))

print("Precision:",
      precision_score(y_test, rf_pred))

print("Recall:",
      recall_score(y_test, rf_pred))

print("F1 Score:",
      f1_score(y_test, rf_pred))

print("ROC AUC:",
      roc_auc_score(y_test, rf_prob))

# ============================================================
# REGRESSION
# Predict Traffic Volume
# ============================================================

X_reg = df[features]
y_reg = df["traffic_volume"]

X_train, X_test, y_train, y_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

# ------------------------------------------------------------
# Linear Regression
# ------------------------------------------------------------

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_pred = linear_model.predict(X_test)

print("\n==============================")
print("LINEAR REGRESSION")
print("==============================")

print("MAE:",
      mean_absolute_error(y_test, linear_pred))

print("R²:",
      r2_score(y_test, linear_pred))

# ------------------------------------------------------------
# Random Forest Regressor
# ------------------------------------------------------------

rf_regressor = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_regressor.fit(X_train, y_train)

rf_pred = rf_regressor.predict(X_test)

print("\n==============================")
print("RANDOM FOREST REGRESSOR")
print("==============================")

print("MAE:",
      mean_absolute_error(y_test, rf_pred))

print("R²:",
      r2_score(y_test, rf_pred))

# ============================================================
# END OF PROGRAM
# ============================================================