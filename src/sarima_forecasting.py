import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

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

print("Loading demand dataset...")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"],
    index_col="date"
)

series = df["total_demand"].astype(float)
series = series.asfreq("D")

# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------

TEST_DAYS = 90

train = series.iloc[:-TEST_DAYS]
test = series.iloc[-TEST_DAYS:]

print("\nTraining days:", len(train))
print("Testing days:", len(test))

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
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE_Percent": round(wape, 2)
    }

# --------------------------------------------------
# SARIMA MODEL
# --------------------------------------------------

print("\nTraining SARIMA model...")

model = SARIMAX(
    train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

fitted_model = model.fit(
    disp=False,
    maxiter=200
)

print("\nSARIMA MODEL SUMMARY")
print(fitted_model.summary())

# --------------------------------------------------
# FORECAST
# --------------------------------------------------

forecast_result = fitted_model.get_forecast(
    steps=TEST_DAYS
)

forecast = forecast_result.predicted_mean

confidence = forecast_result.conf_int()

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

sarima_metrics = evaluate(
    test,
    forecast
)

print("\nSARIMA PERFORMANCE")
print(sarima_metrics)

# --------------------------------------------------
# COMPARISON
# --------------------------------------------------

comparison_path = (
    OUTPUT_DIR / "model_comparison.csv"
)

existing = pd.read_csv(
    comparison_path,
    index_col=0
)

existing.loc["SARIMA"] = sarima_metrics

existing = existing.sort_values(
    by="WAPE_Percent"
)

print("\nUPDATED MODEL LEADERBOARD")
print(existing.to_string())

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

results = pd.DataFrame({
    "actual": test,
    "sarima_forecast": forecast,
    "lower_confidence": confidence.iloc[:, 0],
    "upper_confidence": confidence.iloc[:, 1]
})

results.to_csv(
    OUTPUT_DIR / "sarima_predictions.csv"
)

existing.to_csv(
    comparison_path
)

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

plt.figure(figsize=(15, 7))

plt.plot(
    test.index,
    test.values,
    label="Actual Demand"
)

plt.plot(
    forecast.index,
    forecast.values,
    label="SARIMA Forecast"
)

plt.fill_between(
    forecast.index,
    confidence.iloc[:, 0],
    confidence.iloc[:, 1],
    alpha=0.2,
    label="Confidence Interval"
)

plt.title("SARIMA Demand Forecast")
plt.xlabel("Date")
plt.ylabel("Units Sold")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sarima_forecast.png",
    dpi=300
)

plt.show()

print("\nSARIMA forecasting completed.")