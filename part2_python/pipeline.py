"""Setting up pipeline for Metro Interstate Traffic Volume data."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = {
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
}
NUMERIC_COLUMNS = ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]

""" Define module's logger with console and for file handlers."""
def configure_logging(log_file: Path, level: str = "INFO") -> None:
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {level}")

    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(numeric_level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    console_handler = logging.StreamHandler()
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

""" To load CSV file and parsing data for errors."""
def load_data(input_path: Path) -> pd.DataFrame:
    try:
        data = pd.read_csv(input_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Input file not found: {input_path}") from exc
    except PermissionError as exc:
        raise PermissionError(f"Permission denied: {input_path}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not parse CSV file: {input_path}") from exc

    logger.info("Loaded raw data successfully: %d rows and %d columns", *data.shape)
    return data

"""Validate required columns from CSV file, before any cleaning the data."""
def validate_schema(data: pd.DataFrame) -> None:
    missing = sorted(EXPECTED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(f"Schema validation failed. Missing columns: {missing}")
    logger.info("Schema validation passed: all %d expected columns are present", len(EXPECTED_COLUMNS))

"""Standardizing whitespace, letter case, and missing info and incomplete holiday labels."""
def standardise_categories(data: pd.DataFrame) -> pd.DataFrame:
    cleaned = data.copy()

    holiday_missing = cleaned["holiday"].isna() | cleaned["holiday"].astype("string").str.strip().eq("")
    holiday_count = int(holiday_missing.sum())
    if holiday_count:
        cleaned.loc[holiday_missing, "holiday"] = "No Holiday"
        logger.warning("Modified %d rows: missing holiday values standardised to 'No Holiday'", holiday_count)
    else:
        logger.info("Holiday categories required no missing-value standardisation")

    for column in ["holiday", "weather_main", "weather_description"]:
        original = cleaned[column].copy()
        values = cleaned[column].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        if column == "weather_main":
            values = values.str.title()
        elif column == "weather_description":
            values = values.str.lower()
        cleaned[column] = values
        changed = int((original.astype("string") != cleaned[column]).fillna(False).sum())
        if changed:
            logger.warning("Modified %d rows: standardised categorical values in %s", changed, column)
        else:
            logger.info("No inconsistent categorical formatting found in %s", column)

    return cleaned

"""Check for incorrect date_time and remove rows with invalid timestamps."""
def parse_dates(data: pd.DataFrame) -> pd.DataFrame:
    cleaned = data.copy()
    parsed = pd.to_datetime(cleaned["date_time"], errors="coerce")
    invalid_count = int(parsed.isna().sum())
    cleaned["date_time"] = parsed

    if invalid_count:
        cleaned = cleaned.loc[cleaned["date_time"].notna()].copy()
        logger.warning("Dropped %d rows: invalid or missing date_time values", invalid_count)
    else:
        logger.info("Parsed date_time successfully: no invalid timestamps found")
    return cleaned

"""Impuation : Convert expected numeric columns; invalid text becomes missing."""
def convert_numeric_columns(data: pd.DataFrame) -> pd.DataFrame:
    cleaned = data.copy()
    for column in NUMERIC_COLUMNS:
        before_missing = cleaned[column].isna().sum()
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        introduced = int(cleaned[column].isna().sum() - before_missing)
        if introduced:
            logger.warning("Modified %d rows: non-numeric %s values marked for imputation", introduced, column)
        else:
            logger.info("Numeric validation passed for %s", column)
    return cleaned

"""Removing duplicate records."""
def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    duplicate_count = int(data.duplicated().sum())
    if duplicate_count:
        cleaned = data.drop_duplicates().copy()
        logger.warning("Dropped %d rows: exact duplicates", duplicate_count)
        return cleaned
    logger.info("Duplicate check passed: no exact duplicate rows found")
    return data.copy()

"""Replace or assignment-defined outliers with NaN."""
def mark_impossible_values(data: pd.DataFrame) -> pd.DataFrame:
    cleaned = data.copy()
    rules = {
        "temp": cleaned["temp"].isna() | (cleaned["temp"] <= 0),
        "rain_1h": cleaned["rain_1h"].isna() | (cleaned["rain_1h"] < 0) | (cleaned["rain_1h"] > 9000),
        "snow_1h": cleaned["snow_1h"].isna() | (cleaned["snow_1h"] < 0),
        "clouds_all": cleaned["clouds_all"].isna() | ~cleaned["clouds_all"].between(0, 100),
        "traffic_volume": cleaned["traffic_volume"].isna() | (cleaned["traffic_volume"] < 0),
    }
    reasons = {
        "temp": "temperature was missing or at/below 0 Kelvin",
        "rain_1h": "rainfall was missing, negative, or above 9,000 mm",
        "snow_1h": "snowfall was missing or negative",
        "clouds_all": "cloud cover was missing or outside 0-100 percent",
        "traffic_volume": "traffic volume was missing or negative",
    }

    for column, mask in rules.items():
        count = int(mask.sum())
        if count:
            cleaned.loc[mask, column] = np.nan
            logger.warning("Modified %d rows in %s: %s; values set to missing", count, column, reasons[column])
        else:
            logger.info("Outlier validation passed for %s", column)
    return cleaned

"""Impute missing numeric values with each calendar month's median.
If a month has no valid median, the overall column median is used as fallback. """

def impute_by_month(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:

    cleaned = data.copy()
    month_series = cleaned["date_time"].dt.month

    for column in columns:
        total_imputed = 0
        global_median = cleaned[column].median()
        if pd.isna(global_median):
            raise ValueError(f"Cannot impute {column}: no valid values are available")

        for month in range(1, 13):
            mask = (month_series == month) & cleaned[column].isna()
            affected = int(mask.sum())
            if affected == 0:
                continue

            monthly_median = cleaned.loc[(month_series == month) & cleaned[column].notna(), column].median()
            fill_value = global_median if pd.isna(monthly_median) else monthly_median
            cleaned.loc[mask, column] = fill_value
            total_imputed += affected
            logger.warning(
                "Imputed %d rows in %s for month %02d using median %.3f",
                affected, column, month, fill_value,
            )

        logger.info("Monthly median imputation completed for %s: %d rows imputed", column, total_imputed)

    return cleaned

"""Run all pipeline stages in a  order and save the cleaned CSV."""
def run_pipeline(input_path: Path, output_path: Path) -> pd.DataFrame:
    data = load_data(input_path)
    validate_schema(data)
    data = standardise_categories(data)
    data = parse_dates(data)
    data = convert_numeric_columns(data)
    data = remove_duplicates(data)
    data = mark_impossible_values(data)
    data = impute_by_month(data, NUMERIC_COLUMNS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data.to_csv(output_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    except (OSError, PermissionError) as exc:
        raise OSError(f"Could not write cleaned data to {output_path}") from exc

    logger.info("Saved cleaned data successfully: %d rows and %d columns to %s", *data.shape, output_path)
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean Metro Interstate Traffic Volume CSV data.")
    parser.add_argument("--input", type=Path, default=Path("Metro_Interstate_Traffic_Volume.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/traffic_cleaned.csv"))
    parser.add_argument("--log-file", type=Path, default=Path("logs/pipeline.log"))
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        configure_logging(args.log_file, args.log_level)
        run_pipeline(args.input, args.output)
        return 0
    except (FileNotFoundError, PermissionError, ValueError, OSError, pd.errors.ParserError) as exc:
        if not logger.handlers:
            logging.basicConfig(level=logging.ERROR)
        logger.error("Pipeline could not complete: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
