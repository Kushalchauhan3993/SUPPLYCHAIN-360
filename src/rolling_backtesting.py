import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "daily_demand.csv"
)

OUTPUT_DIR = BASE_DIR / "reports" / "forecasting"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading daily demand data...")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"],
    index_col="date"
)

series = df["total_demand"].astype(float).asfreq("D")

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TEST_DAYS = 30

CUTOFF_DATES = [
    "2016-09-30",
    "2016-12-31",
    "2017-03-31",
    "2017-06-30"
]

# --------------------------------------------------
# METRICS
# --------------------------------------------------

def evaluate(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    wape = (
        np.sum(np.abs(actual - predicted))
        / np.sum(np.abs(actual))
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_Percent": wape
    }


# --------------------------------------------------
# BACKTESTING
# --------------------------------------------------

all_results = []

for fold_number, cutoff in enumerate(CUTOFF_DATES, start=1):

    cutoff = pd.Timestamp(cutoff)

    train = series.loc[:cutoff]

    test = series.loc[
        cutoff + pd.Timedelta(days=1):
        cutoff + pd.Timedelta(days=TEST_DAYS)
    ]

    if len(test) != TEST_DAYS:
        print(f"Skipping Fold {fold_number}: insufficient test data.")
        continue

    print(f"\nRunning Fold {fold_number}")
    print("Training observations:", len(train))
    print("Testing period:", test.index.min().date(),
          "to", test.index.max().date())

    # ----------------------------------------------
    # NAIVE
    # ----------------------------------------------

    naive_forecast = np.repeat(
        train.iloc[-1],
        TEST_DAYS
    )

    # ----------------------------------------------
    # MOVING AVERAGE
    # ----------------------------------------------

    moving_average_forecast = np.repeat(
        train.iloc[-7:].mean(),
        TEST_DAYS
    )

    # ----------------------------------------------
    # SIMPLE EXPONENTIAL SMOOTHING
    # ----------------------------------------------

    ses_model = SimpleExpSmoothing(
        train,
        initialization_method="estimated"
    ).fit(optimized=True)

    ses_forecast = ses_model.forecast(TEST_DAYS)

    # ----------------------------------------------
    # SARIMA
    # ----------------------------------------------

    sarima_model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    sarima_fitted = sarima_model.fit(
        disp=False,
        maxiter=200
    )

    sarima_forecast = sarima_fitted.forecast(
        TEST_DAYS
    )

    # ----------------------------------------------
    # COLLECT RESULTS
    # ----------------------------------------------

    predictions = {
        "Naive": naive_forecast,
        "Moving Average": moving_average_forecast,
        "SES": ses_forecast.values,
        "SARIMA": sarima_forecast.values
    }

    for model_name, prediction in predictions.items():

        metrics = evaluate(
            test.values,
            prediction
        )

        all_results.append({
            "Fold": fold_number,
            "Cutoff": cutoff.date(),
            "Model": model_name,
            **metrics
        })

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

results = pd.DataFrame(all_results)

print("\nFOLD-WISE RESULTS")
print(results.round(2).to_string(index=False))

# --------------------------------------------------
# AGGREGATED MODEL PERFORMANCE
# --------------------------------------------------

summary = (
    results.groupby("Model")
    .agg(
        Average_MAE=("MAE", "mean"),
        Average_RMSE=("RMSE", "mean"),
        Average_WAPE=("WAPE_Percent", "mean"),
        WAPE_Std=("WAPE_Percent", "std")
    )
    .sort_values("Average_WAPE")
)

print("\nROLLING BACKTEST LEADERBOARD")
print(summary.round(2).to_string())

# --------------------------------------------------
# SAVE
# --------------------------------------------------

results.to_csv(
    OUTPUT_DIR / "rolling_backtest_results.csv",
    index=False
)

summary.to_csv(
    OUTPUT_DIR / "rolling_backtest_summary.csv"
)

print("\nRolling-origin backtesting completed.")
print("Reports saved to:", OUTPUT_DIR)