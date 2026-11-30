# ==========================================================
# TASK 5 - TRAFFIC RECOMMENDATION SYSTEM
# ==========================================================

import logging
import pandas as pd

# ==========================================================
# LOGGING
# ==========================================================
logger = logging.getLogger("Trf_reco_sys")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler("task5_recommendation.log"),
        logging.StreamHandler()
    ]
)



# ==========================================================
# LOAD DATA
# ==========================================================

DATA_FILE = "traffic_cleaned.csv"

logger.info("Loading traffic dataset")

df = pd.read_csv(DATA_FILE)

logger.info(
    "Dataset loaded (%d rows, %d columns)",
    df.shape[0],
    df.shape[1]
)

# ==========================================================
# CREATE TIME FEATURES
# ==========================================================

df["date_time"] = pd.to_datetime(df["date_time"])

df["hour"] = df["date_time"].dt.hour
df["day_of_week"] = df["date_time"].dt.dayofweek

df["day_type"] = df["day_of_week"].apply(
    lambda x: "Weekday" if x < 5 else "Weekend"
)

logger.info("Time features created")

# ==========================================================
# HOURLY TRAFFIC ANALYSIS
# ==========================================================

traffic_by_hour = (
    df.groupby(
        ["day_type", "hour"]
    )["traffic_volume"]
    .mean()
    .reset_index()
)

logger.info(
    "Traffic trends by hour calculated"
)

# ==========================================================
# BEST WEEKDAY PERIOD
# ==========================================================

weekday_data = traffic_by_hour[
    traffic_by_hour["day_type"] == "Weekday"
]

best_weekday = weekday_data.loc[
    weekday_data["traffic_volume"].idxmin()
]

# ==========================================================
# BEST WEEKEND PERIOD
# ==========================================================

weekend_data = traffic_by_hour[
    traffic_by_hour["day_type"] == "Weekend"
]

best_weekend = weekend_data.loc[
    weekend_data["traffic_volume"].idxmin()
]

# ==========================================================
# WEATHER ANALYSIS
# ==========================================================

weather_analysis = (
    df.groupby("weather_main")
      ["traffic_volume"]
      .mean()
      .sort_values()
)

best_weather = weather_analysis.index[0]

logger.info(
    "Weather analysis completed"
)

# ==========================================================
# BUILD RECOMMENDATIONS
# ==========================================================

weekday_hour = int(best_weekday["hour"])
weekend_hour = int(best_weekend["hour"])

weekday_message = (
    f"For a weekday journey, consider travelling "
    f"between {weekday_hour:02d}:00 and "
    f"{(weekday_hour + 1) % 24:02d}:00, "
    f"when historical traffic volumes are typically lower."
)

weekend_message = (
    f"For a weekend journey, consider travelling "
    f"between {weekend_hour:02d}:00 and "
    f"{(weekend_hour + 1) % 24:02d}:00, "
    f"when historical traffic volumes are typically lower."
)

weather_message = (
    f"Historical analysis indicates that "
    f"{best_weather} weather conditions are associated "
    f"with lower average traffic volumes."
)

# ==========================================================
# SAVE RECOMMENDATIONS
# ==========================================================

recommendations = pd.DataFrame({
    "Recommendation": [
        weekday_message,
        weekend_message,
        weather_message
    ]
})

recommendations.to_csv(
    "travel_recommendations.csv",
    index=False
)

logger.info(
    "Recommendations saved to travel_recommendations.csv"
)

# ==========================================================
# USER OUTPUT
# ==========================================================

print("\n===== TRAFFIC RECOMMENDATION SYSTEM =====\n")

print(weekday_message)
print()

print(weekend_message)
print()

print(weather_message)

print(
    "\nRecommendations saved to travel_recommendations.csv"
)