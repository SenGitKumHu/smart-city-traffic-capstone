"""
traffic_cli.py
Mini Traffic Analytics Application
Commands:
1. traffic_at
2. high_traffic
3. weekday_weekend
4. travel_times
Logging Requirements:
- Log command name and arguments (INFO)
- Log invalid user input (ERROR)
"""

import argparse
import logging
import pandas as pd


# --------------------------------------------------
# Logger
# --------------------------------------------------
logger = logging.getLogger("Min Traffic AnApp")

def configure_logging(log_file, log_level="INFO"):
    level = getattr(logging, log_level.upper())
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler = logging.FileHandler(
        log_file,
        mode="a",
        encoding="utf-8"
    )

    console_handler = logging.StreamHandler()

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


# Command 1
# Query Traffic at DateTime

def traffic_at(df, datetime_value):

    try:
        query_time = pd.to_datetime(datetime_value)
    except ValueError:

        logger.error(
            "Invalid date supplied: %s",
            datetime_value
        )

        print(
            "ERROR: Invalid date format. "
            "Use YYYY-MM-DD HH:MM:SS"
        )
        return

    result = df[
        df["date_time"] == query_time
    ]

    if result.empty:

        print(
            "No traffic record found."
        )

    else:

        print(result[
            [
                "date_time",
                "traffic_volume",
                "weather_main"
            ]
        ])



# Command 2
# High Traffic Periods


def high_traffic(df):

    threshold = (
        df["traffic_volume"]
        .quantile(0.75)
    )

    result = df[
        df["traffic_volume"]
        >= threshold
    ]

    print("\nHigh Traffic Records")
    print(result[
        [
            "date_time",
            "traffic_volume"
        ]
    ].head(20))


# Command 3
# Weekday vs Weekend


def weekday_vs_weekend(df):

    result = (
        df.groupby("is_weekend")
        ["traffic_volume"]
        .mean()
    )

    result.index = [
        "Weekday",
        "Weekend"
    ]

    print("\nAverage Traffic")

    print(result)



# Command 4
# Recommended Travel Times


def recommended_travel_times(df):

    hourly = (
        df.groupby("hour")
        ["traffic_volume"]
        .mean()
    )

    lowest_hours = (
        hourly
        .sort_values()
        .head(5)
    )

    print(
        "\nRecommended Travel Hours "
        "(Lowest Traffic)"
    )

    print(lowest_hours)


# Command 5
# Weather and Traffic Information

def weather_traffic_info(df):

    result = (
        df.groupby("weather_main")
        ["traffic_volume"]
        .mean()
        .sort_values(ascending=False)
    )

    print("\nAverage Traffic Volume by Weather Condition\n")

    print(result)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Traffic Analytics CLI"
    )

    parser.add_argument(
        "--data",
        required=True
    )

    parser.add_argument(
        "--command",
        required=True,
        choices=[
            "traffic_at",
            "high_traffic",
            "weekday_weekend",
            "travel_times",
            "weather_traffic"
        ]
    )

    parser.add_argument(
        "--datetime",
        help="Date time for traffic_at command"
    )

    parser.add_argument(
        "--log-file",
        default="logs/traffic_cli.log"
    )

    args = parser.parse_args()

    configure_logging(
        args.log_file
    )

    # Validate required datetime argument
    if args.command == "traffic_at" and not args.datetime:
        logger.error(
            "Missing required argument --datetime for traffic_at command"
        )

        print(
            "ERROR: Please provide --datetime "
            "YYYY-MM-DD HH:MM:SS"
        )

        return

    logger.info(
        "Command invoked: %s | Arguments: %s",
        args.command,
        vars(args)
    )

    df = pd.read_csv(
        args.data
    )

    df["date_time"] = pd.to_datetime(
        df["date_time"]
    )

    if args.command == "traffic_at":

        traffic_at(
            df,
            args.datetime
        )

    elif args.command == "high_traffic":

        high_traffic(df)

    elif args.command == "weekday_weekend":

        weekday_vs_weekend(df)

    elif args.command == "travel_times":

        recommended_travel_times(df)

    elif args.command == "weather_traffic":

        weather_traffic_info(df)

if __name__ == "__main__":
    main()