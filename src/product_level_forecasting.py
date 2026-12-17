import pandas as pd
import numpy as np
import os

from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = "reports/product_analysis/top_20_weekly_demand_matrix.csv"

PRODUCT_FILE = "reports/product_analysis/top_20_products.csv"

OUTPUT_DIR = "reports/forecasting/product_level"

TEST_WEEKS = 12
MOVING_AVERAGE_WINDOW = 4
CROSTON_ALPHA = 0.10

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("SUPPLYCHAIN 360 - PRODUCT LEVEL DEMAND FORECASTING")
print("=" * 65)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading weekly product demand...")

demand = pd.read_csv(INPUT_FILE, index_col=0, parse_dates=True)

products = pd.read_csv(PRODUCT_FILE)

demand.index = pd.to_datetime(demand.index)

demand = demand.sort_index()

demand = demand.apply(pd.to_numeric, errors="coerce").fillna(0)

print("Weekly observations:", len(demand))
print("Products:", len(demand.columns))

if len(demand) <= TEST_WEEKS:
    raise ValueError("Not enough observations for the selected test period.")

# Align product identifiers as strings.

products["product_card_id"] = products["product_card_id"].astype(str)
demand.columns = demand.columns.astype(str)

# Remove any duplicate product columns if present.

demand = demand.loc[:, ~demand.columns.duplicated()]

# ============================================================
# 3. TRAIN-TEST SPLIT
# ============================================================

train = demand.iloc[:-TEST_WEEKS].copy()

test = demand.iloc[-TEST_WEEKS:].copy()

print("\nTRAINING PERIOD")
print("Start:", train.index.min().date())
print("End:", train.index.max().date())
print("Weeks:", len(train))

print("\nTESTING PERIOD")
print("Start:", test.index.min().date())
print("End:", test.index.max().date())
print("Weeks:", len(test))


# ============================================================
# 4. METRIC CALCULATION
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    predicted = np.maximum(predicted, 0)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    total_actual = np.sum(np.abs(actual))

    if total_actual == 0:
        wape = np.nan
    else:
        wape = (
            np.sum(np.abs(actual - predicted)) /
            total_actual
        ) * 100

    return mae, rmse, wape


# ============================================================
# 5. SIMPLE EXPONENTIAL SMOOTHING
# ============================================================

def forecast_ses(series, forecast_period):

    model = SimpleExpSmoothing(
        series.astype(float),
        initialization_method="estimated"
    )

    fitted_model = model.fit(optimized=True)

    forecast = fitted_model.forecast(forecast_period)

    return np.maximum(np.asarray(forecast), 0)


# ============================================================
# 6. MOVING AVERAGE
# ============================================================

def forecast_moving_average(series, forecast_period):

    recent_average = series.tail(
        MOVING_AVERAGE_WINDOW
    ).mean()

    forecast = np.repeat(
        recent_average,
        forecast_period
    )

    return np.maximum(forecast, 0)


# ============================================================
# 7. CROSTON'S METHOD
# ============================================================

def forecast_croston(series, forecast_period, alpha=0.10):

    values = np.asarray(series, dtype=float)

    nonzero_positions = np.flatnonzero(values > 0)

    if len(nonzero_positions) == 0:
        return np.zeros(forecast_period)

    first_position = nonzero_positions[0]

    demand_size = values[first_position]

    interval = first_position + 1

    previous_position = first_position

    for position in nonzero_positions[1:]:

        current_demand = values[position]

        current_interval = position - previous_position

        demand_size = (
            alpha * current_demand +
            (1 - alpha) * demand_size
        )

        interval = (
            alpha * current_interval +
            (1 - alpha) * interval
        )

        previous_position = position

    if interval <= 0:
        rate = 0
    else:
        rate = demand_size / interval

    return np.repeat(rate, forecast_period)


# ============================================================
# 8. FORECAST EACH PRODUCT
# ============================================================

print("\nStarting product-level forecasting...")

metric_results = []

forecast_results = []

for product_id in train.columns:

    print("\nProcessing product:", product_id)

    training_series = train[product_id]

    actual_values = test[product_id].values

    product_info = products[
        products["product_card_id"] == product_id
    ]

    if len(product_info) > 0:
        product_name = product_info.iloc[0]["product_name"]
    else:
        product_name = "Unknown Product"

    models = {
        "SES": forecast_ses,
        "Moving Average": forecast_moving_average,
        "Croston": forecast_croston
    }

    for model_name, model_function in models.items():

        try:

            if model_name == "Croston":

                predictions = model_function(
                    training_series,
                    TEST_WEEKS,
                    CROSTON_ALPHA
                )

            else:

                predictions = model_function(
                    training_series,
                    TEST_WEEKS
                )

            mae, rmse, wape = calculate_metrics(
                actual_values,
                predictions
            )

            metric_results.append({
                "product_card_id": product_id,
                "product_name": product_name,
                "model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "WAPE_Percent": wape
            })

            for date, actual, predicted in zip(
                test.index,
                actual_values,
                predictions
            ):

                forecast_results.append({
                    "product_card_id": product_id,
                    "product_name": product_name,
                    "date": date,
                    "model": model_name,
                    "actual_demand": actual,
                    "predicted_demand": predicted,
                    "absolute_error": abs(actual - predicted)
                })

        except Exception as error:

            print(
                f"Model failed: {model_name} | "
                f"Product: {product_id} | Error: {error}"
            )


# ============================================================
# 9. SAVE MODEL PERFORMANCE
# ============================================================

metrics_df = pd.DataFrame(metric_results)

if metrics_df.empty:
    raise RuntimeError("No forecasting models completed successfully.")

metrics_df.to_csv(
    f"{OUTPUT_DIR}/product_model_performance.csv",
    index=False
)

forecasts_df = pd.DataFrame(forecast_results)

forecasts_df.to_csv(
    f"{OUTPUT_DIR}/product_forecasts.csv",
    index=False
)


# ============================================================
# 10. FIND BEST MODEL FOR EACH PRODUCT
# ============================================================

print("\nSelecting the best model for each product...")

best_models = (
    metrics_df
    .dropna(subset=["WAPE_Percent"])
    .sort_values("WAPE_Percent")
    .groupby("product_card_id")
    .first()
    .reset_index()
)

best_models.to_csv(
    f"{OUTPUT_DIR}/best_model_per_product.csv",
    index=False
)


# ============================================================
# 11. OVERALL MODEL COMPARISON
# ============================================================

overall_comparison = (
    metrics_df
    .groupby("model")
    .agg(
        Average_MAE=("MAE", "mean"),
        Average_RMSE=("RMSE", "mean"),
        Average_WAPE=("WAPE_Percent", "mean"),
        Products_Evaluated=("product_card_id", "nunique")
    )
    .reset_index()
    .sort_values("Average_WAPE")
)

overall_comparison.to_csv(
    f"{OUTPUT_DIR}/overall_model_comparison.csv",
    index=False
)


# ============================================================
# 12. MODEL SELECTION SUMMARY
# ============================================================

model_selection = (
    best_models
    .groupby("model")
    .size()
    .reset_index(name="Products_Won")
    .sort_values("Products_Won", ascending=False)
)

model_selection.to_csv(
    f"{OUTPUT_DIR}/model_selection_summary.csv",
    index=False
)


# ============================================================
# 13. PRINT RESULTS
# ============================================================

print("\n" + "=" * 65)
print("OVERALL MODEL COMPARISON")
print("=" * 65)

print(
    overall_comparison.round(3).to_string(index=False)
)

print("\n" + "=" * 65)
print("BEST MODEL FOR EACH PRODUCT")
print("=" * 65)

print(
    best_models[
        [
            "product_name",
            "model",
            "MAE",
            "RMSE",
            "WAPE_Percent"
        ]
    ].round(3).to_string(index=False)
)

print("\n" + "=" * 65)
print("MODEL SELECTION SUMMARY")
print("=" * 65)

print(model_selection.to_string(index=False))


# ============================================================
# 14. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("PRODUCT LEVEL FORECASTING COMPLETED")
print("=" * 65)

print("\nReports saved in:", OUTPUT_DIR)

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)