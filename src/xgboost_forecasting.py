import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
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

print("Loading demand dataset...")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"],
    index_col="date"
)

df = df.sort_index()

# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

print("\nCreating forecasting features...")

df["lag_1"] = df["total_demand"].shift(1)
df["lag_7"] = df["total_demand"].shift(7)
df["lag_14"] = df["total_demand"].shift(14)
df["lag_28"] = df["total_demand"].shift(28)

df["rolling_mean_7"] = (
    df["total_demand"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

df["rolling_mean_14"] = (
    df["total_demand"]
    .shift(1)
    .rolling(window=14)
    .mean()
)

df["rolling_mean_28"] = (
    df["total_demand"]
    .shift(1)
    .rolling(window=28)
    .mean()
)

df["day_of_week"] = df.index.day_of_week
df["month"] = df.index.month
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

df = df.dropna()

# --------------------------------------------------
# DEFINE FEATURES AND TARGET
# --------------------------------------------------

FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "day_of_week",
    "month",
    "is_weekend"
]

X = df[FEATURES]
y = df["total_demand"]

# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------

TEST_DAYS = 90

X_train = X.iloc[:-TEST_DAYS]
X_test = X.iloc[-TEST_DAYS:]

y_train = y.iloc[:-TEST_DAYS]
y_test = y.iloc[-TEST_DAYS:]

print("\nDATA SPLIT")
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

# --------------------------------------------------
# TRAIN XGBOOST
# --------------------------------------------------

print("\nTraining XGBoost model...")

model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="mae",
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train,
    verbose=False
)

# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test)

predictions = np.maximum(predictions, 0)

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

wape = (
    np.sum(np.abs(y_test.values - predictions))
    / np.sum(np.abs(y_test.values))
) * 100

print("\nXGBOOST PERFORMANCE")

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("WAPE:", round(wape, 2), "%")

# --------------------------------------------------
# RESULTS DATAFRAME
# --------------------------------------------------

results = pd.DataFrame(
    {
        "actual": y_test,
        "xgboost_forecast": predictions
    },
    index=y_test.index
)

results.to_csv(
    OUTPUT_DIR / "xgboost_predictions.csv"
)

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame(
    {
        "feature": FEATURES,
        "importance": model.feature_importances_
    }
).sort_values(
    by="importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

importance.to_csv(
    OUTPUT_DIR / "xgboost_feature_importance.csv",
    index=False
)

# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

metrics_path = OUTPUT_DIR / "model_comparison.csv"

comparison = pd.read_csv(
    metrics_path,
    index_col=0
)

comparison.loc["XGBoost"] = {
    "MAE": round(mae, 2),
    "RMSE": round(rmse, 2),
    "WAPE_Percent": round(wape, 2)
}

comparison = comparison.sort_values(
    by="WAPE_Percent"
)

comparison.to_csv(metrics_path)

print("\nUPDATED MODEL LEADERBOARD")
print(comparison.to_string())

# --------------------------------------------------
# FORECAST VISUALIZATION
# --------------------------------------------------

plt.figure(figsize=(15, 7))

plt.plot(
    y_test.index,
    y_test.values,
    label="Actual Demand",
    linewidth=2
)

plt.plot(
    y_test.index,
    predictions,
    label="XGBoost Forecast"
)

plt.title("XGBoost Daily Demand Forecast")
plt.xlabel("Date")
plt.ylabel("Units Sold")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "xgboost_forecast.png",
    dpi=300
)

plt.show()

# --------------------------------------------------
# FEATURE IMPORTANCE VISUALIZATION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.barh(
    importance["feature"],
    importance["importance"]
)

plt.gca().invert_yaxis()

plt.title("XGBoost Feature Importance")
plt.xlabel("Importance")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "xgboost_feature_importance.png",
    dpi=300
)

plt.show()

print("\nXGBoost forecasting completed.")
print("Reports saved to:", OUTPUT_DIR)