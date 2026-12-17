import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from statsmodels.tsa.holtwinters import (
    SimpleExpSmoothing,
    ExponentialSmoothing
)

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

series = df["total_demand"].astype(float)

# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------

TEST_DAYS = 90

train = series.iloc[:-TEST_DAYS]
test = series.iloc[-TEST_DAYS:]

print("\nTRAINING PERIOD")
print(train.index.min(), "to", train.index.max())

print("\nTESTING PERIOD")
print(test.index.min(), "to", test.index.max())

# --------------------------------------------------
# EVALUATION FUNCTION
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
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE_Percent": round(wape, 2)
    }

# --------------------------------------------------
# MODEL 1: SIMPLE EXPONENTIAL SMOOTHING
# --------------------------------------------------

print("\nTraining Simple Exponential Smoothing...")

ses_model = SimpleExpSmoothing(
    train,
    initialization_method="estimated"
).fit(optimized=True)

ses_forecast = ses_model.forecast(TEST_DAYS)

# --------------------------------------------------
# MODEL 2: HOLT-WINTERS
# --------------------------------------------------

print("\nTraining Holt-Winters model...")

hw_model = ExponentialSmoothing(
    train,
    trend="add",
    seasonal="add",
    seasonal_periods=7,
    initialization_method="estimated"
).fit(optimized=True)

hw_forecast = hw_model.forecast(TEST_DAYS)

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

results = pd.DataFrame(
    {
        "actual": test.values,
        "simple_exponential_smoothing": ses_forecast.values,
        "holt_winters": hw_forecast.values
    },
    index=test.index
)

# --------------------------------------------------
# METRICS
# --------------------------------------------------

metrics = {}

for model in [
    "simple_exponential_smoothing",
    "holt_winters"
]:

    metrics[model] = evaluate(
        results["actual"],
        results[model]
    )

metrics_df = pd.DataFrame(metrics).T

# --------------------------------------------------
# COMPARE WITH BASELINES
# --------------------------------------------------

baseline_path = OUTPUT_DIR / "baseline_metrics.csv"

if baseline_path.exists():

    baseline_metrics = pd.read_csv(
        baseline_path,
        index_col=0
    )

    metrics_df = pd.concat(
        [baseline_metrics, metrics_df]
    )

metrics_df = metrics_df.sort_values(
    by="WAPE_Percent"
)

print("\nCOMPLETE MODEL COMPARISON")
print(metrics_df.to_string())

print(
    "\nBest model:",
    metrics_df.index[0]
)

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

results.to_csv(
    OUTPUT_DIR / "advanced_predictions.csv"
)

metrics_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv"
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
    results["simple_exponential_smoothing"],
    label="Simple Exponential Smoothing"
)

plt.plot(
    results.index,
    results["holt_winters"],
    label="Holt-Winters"
)

plt.title("Advanced Demand Forecasting")
plt.xlabel("Date")
plt.ylabel("Units Sold")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "advanced_forecast_comparison.png",
    dpi=300
)

plt.show()

print("\nAdvanced forecasting completed.")
print("Reports saved to:", OUTPUT_DIR)
