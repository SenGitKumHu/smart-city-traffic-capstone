"""
Task 3 - Traffic Pattern Visualisation
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Logger
# --------------------------------------------------

logger = logging.getLogger("Trfic Pattr Vishu")


def configure_logging(log_file):

    logger.setLevel(logging.INFO)

    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
       "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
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
# Save Figure Helper
# --------------------------------------------------

def save_figure(filepath):

    plt.tight_layout()
    plt.savefig(filepath)

    logger.info(
        "Figure saved successfully: %s",
        filepath
    )

    plt.close()



# Traffic by Hour

def traffic_by_hour(df, output_folder):

    hourly = (
        df.groupby("hour")["traffic_volume"]
        .mean()
    )

    plt.figure(figsize=(8, 5))

    hourly.plot(
        marker="o"
    )

    plt.title(
        "Average Traffic Volume by Hour"
    )

    plt.xlabel("Hour of Day")
    plt.ylabel("Traffic Volume")

    save_figure(
        output_folder /
        "traffic_by_hour.png"
    )


# Weekday vs Weekend

def weekday_vs_weekend(df, output_folder):

    traffic = (
        df.groupby("is_weekend")
        ["traffic_volume"]
        .mean()
    )

    plt.figure(figsize=(6, 5))

    traffic.index = [
        "Weekday",
        "Weekend"
    ]

    traffic.plot(
        kind="bar"
    )

    plt.title(
        "Average Traffic: Weekday vs Weekend"
    )

    plt.ylabel(
        "Traffic Volume"
    )

    save_figure(
        output_folder /
        "weekday_vs_weekend.png"
    )


# Temperature vs Traffic

def temperature_vs_traffic(
        df,
        output_folder
):

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["temp"],
        df["traffic_volume"],
        alpha=0.3
    )

    plt.title(
        "Temperature vs Traffic Volume"
    )

    plt.xlabel(
        "Temperature (K)"
    )

    plt.ylabel(
        "Traffic Volume"
    )

    save_figure(
        output_folder /
        "temperature_vs_traffic.png"
    )


# Main

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--output-folder",
        required=True
    )

    parser.add_argument(
        "--log-file",
        default="logs/visualisations.log"
    )

    args = parser.parse_args()

    configure_logging(
        args.log_file
    )

    output_folder = Path(
        args.output_folder
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(
        args.input
    )

    traffic_by_hour(
        df,
        output_folder
    )

    weekday_vs_weekend(
        df,
        output_folder
    )

    temperature_vs_traffic(
        df,
        output_folder
    )

    logger.info(
        "All visualisations created successfully."
    )


if __name__ == "__main__":
    main()