import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# PROJECT PATHS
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

print("Loading daily demand dataset...")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"],
    index_col="date"
)

df = df.sort_index()

target = df["total_demand"].astype(float)

# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------

TEST_DAYS = 90

train = target.iloc[:-TEST_DAYS]
test = target.iloc[-TEST_DAYS:]

print("\nDATA SPLIT")
print("Training days:", len(train))
print("Testing days:", len(test))
print("Training end:", train.index.max().date())
print("Testing start:", test.index.min().date())
print("Testing end:", test.index.max().date())

# --------------------------------------------------
# BASELINE 1: NAIVE FORECAST
# --------------------------------------------------

naive_predictions = []
history = list(train)

for actual in test:
    prediction = history[-1]
    naive_predictions.append(prediction)

    # Update with actual observation after forecasting
    history.append(actual)

# --------------------------------------------------
# BASELINE 2: 7-DAY MOVING AVERAGE
# --------------------------------------------------

moving_average_predictions = []
history = list(train)

for actual in test:
    prediction = np.mean(history[-7:])
    moving_average_predictions.append(prediction)

    history.append(actual)

# --------------------------------------------------
# BASELINE 3: SEASONAL NAIVE (7 DAYS)
# --------------------------------------------------

seasonal_predictions = []
history = list(train)

for actual in test:
    prediction = history[-7]
    seasonal_predictions.append(prediction)

    history.append(actual)

# --------------------------------------------------
# COMBINE RESULTS
# --------------------------------------------------

results = pd.DataFrame(
    {
        "actual": test.values,
        "naive": naive_predictions,
        "moving_average_7d": moving_average_predictions,
        "seasonal_naive_7d": seasonal_predictions
    },
    index=test.index
)

# --------------------------------------------------
# EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    wape = (
        np.sum(np.abs(actual - predicted))
        / np.sum(np.abs(actual))
    ) * 100

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE_Percent": round(wape, 2)
    }


metrics = {}

for model in [
    "naive",
    "moving_average_7d",
    "seasonal_naive_7d"
]:

    metrics[model] = calculate_metrics(
        results["actual"],
        results[model]
    )

metrics_df = pd.DataFrame(metrics).T

metrics_df = metrics_df.sort_values(
    by="WAPE_Percent"
)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nBASELINE MODEL PERFORMANCE")
print(metrics_df.to_string())

print(
    "\nBest baseline model:",
    metrics_df.index[0]
)

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results.to_csv(
    OUTPUT_DIR / "baseline_predictions.csv"
)

metrics_df.to_csv(
    OUTPUT_DIR / "baseline_metrics.csv"
)

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

plt.figure(figsize=(15, 7))

plt.plot(
    results.index,
    results["actual"],
    label="Actual Demand",
    linewidth=2
)

plt.plot(
    results.index,
    results["naive"],
    label="Naive Forecast",
    alpha=0.8
)

plt.plot(
    results.index,
    results["moving_average_7d"],
    label="7-Day Moving Average",
    alpha=0.8
)

plt.plot(
    results.index,
    results["seasonal_naive_7d"],
    label="Seasonal Naive",
    alpha=0.8
)

plt.title("Daily Demand — Baseline Forecast Comparison")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "baseline_forecast_comparison.png",
    dpi=300
)

plt.show()

print("\nForecasting reports saved to:")
print(OUTPUT_DIR)