"""
features.py

Feature Engineering Pipeline
Creates ML-ready features from traffic_cleaned.csv

Features Created:
1. Time Features
   - hour
   - day_of_week
   - is_weekend
   - hour_sin
   - hour_cos

2. Weather Features
   - is_raining
   - is_snowing
   - one-hot encoded weather categories

3. Numerical Features
   - temp_scaled
   - traffic_scaled

4. Traffic Target
   - congestion_category
     (Low, Moderate, High, Severe)

Logging:
- INFO: dataset shape before and after feature engineering
- INFO: feature creation steps
- DEBUG: quartile thresholds used for congestion categories
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Logger Configuration
# --------------------------------------------------

logger = logging.getLogger(__name__)


def configure_logging(log_file, log_level="INFO"):

    level = getattr(logging, log_level.upper())

    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(
        log_file,
        mode="w",
        encoding="utf-8"
    )

    console_handler = logging.StreamHandler()

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


# --------------------------------------------------
# Main Feature Engineering Function
# --------------------------------------------------

def feature_engineering(input_file, output_file):

    # -----------------------------------------
    # Load Dataset
    # -----------------------------------------

    df = pd.read_csv(input_file)

    logger.info(
        "Dataset BEFORE feature engineering: %d rows, %d columns",
        df.shape[0],
        df.shape[1]
    )

    df["date_time"] = pd.to_datetime(df["date_time"])

    # -----------------------------------------
    # Time Features
    # -----------------------------------------

    logger.info("Creating time features")

    df["hour"] = df["date_time"].dt.hour
    logger.info("Created feature: hour")

    df["day_of_week"] = df["date_time"].dt.dayofweek
    logger.info("Created feature: day_of_week")

    df["is_weekend"] = np.where(
        df["day_of_week"] >= 5,
        1,
        0
    )
    logger.info("Created feature: is_weekend")

    # Cyclical Encoding

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    logger.info(
        "Created cyclical features: hour_sin and hour_cos"
    )

    # -----------------------------------------
    # Weather Features
    # -----------------------------------------

    logger.info("Creating weather features")

    df["is_raining"] = np.where(
        df["rain_1h"] > 0,
        1,
        0
    )

    logger.info(
        "Created weather feature: is_raining"
    )

    df["is_snowing"] = np.where(
        df["snow_1h"] > 0,
        1,
        0
    )

    logger.info(
        "Created weather feature: is_snowing"
    )

    weather_dummies = pd.get_dummies(
        df["weather_main"],
        prefix="weather"
    )

    df = pd.concat(
        [df, weather_dummies],
        axis=1
    )

    logger.info(
        "Created one-hot encoded weather variables"
    )

    # -----------------------------------------
    # Numerical Features
    # -----------------------------------------

    logger.info(
        "Creating scaled numerical features"
    )

    df["temp_scaled"] = (
        (df["temp"] - df["temp"].min())
        /
        (df["temp"].max() - df["temp"].min())
    )

    logger.info(
        "Created feature: temp_scaled"
    )

    df["traffic_scaled"] = (
        (df["traffic_volume"]
         - df["traffic_volume"].min())
        /
        (df["traffic_volume"].max()
         - df["traffic_volume"].min())
    )

    logger.info(
        "Created feature: traffic_scaled"
    )

    # -----------------------------------------
    # Traffic Target Variable
    # -----------------------------------------

    logger.info(
        "Creating target variable: congestion_category"
    )

    q1 = df["traffic_volume"].quantile(0.25)
    q2 = df["traffic_volume"].quantile(0.50)
    q3 = df["traffic_volume"].quantile(0.75)

    logger.debug(
        "Congestion quartiles: "
        "Q1=%.2f, Q2=%.2f, Q3=%.2f",
        q1,
        q2,
        q3
    )

    congestion_category = []

    for volume in df["traffic_volume"]:

        if volume <= q1:
            congestion_category.append("Low")

        elif volume <= q2:
            congestion_category.append("Moderate")

        elif volume <= q3:
            congestion_category.append("High")

        else:
            congestion_category.append("Severe")

    df["congestion_category"] = (
        congestion_category
    )

    logger.info(
        "Created target variable: congestion_category"
    )

    # -----------------------------------------
    # Final Dataset Shape
    # -----------------------------------------

    logger.info(
        "Dataset AFTER feature engineering: %d rows, %d columns",
        df.shape[0],
        df.shape[1]
    )

    # -----------------------------------------
    # Save Dataset
    # -----------------------------------------

    output_path = Path(output_file)

    if output_path.parent:
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    df.to_csv(
        output_file,
        index=False
    )

    logger.info(
        "Feature engineered dataset saved to %s",
        output_file
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Traffic Feature Engineering Pipeline"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to traffic_cleaned.csv"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path to traffic_features.csv"
    )

    parser.add_argument(
        "--log-file",
        default="logs/feature_engineering.log"
    )

    parser.add_argument(
        "--log-level",
        choices=[
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR"
        ],
        default="INFO"
    )

    args = parser.parse_args()

    try:

        configure_logging(
            args.log_file,
            args.log_level
        )

        feature_engineering(
            args.input,
            args.output
        )

    except Exception:

        logger.error(
            "Feature engineering pipeline failed.",
            exc_info=True
        )


if __name__ == "__main__":
    main()