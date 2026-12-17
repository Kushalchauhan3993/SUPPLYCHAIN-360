import pandas as pd
import numpy as np
import os

INPUT_DIR = "reports/forecasting/product_level"

metrics_file = f"{INPUT_DIR}/product_model_performance.csv"
forecasts_file = f"{INPUT_DIR}/product_forecasts.csv"

print("=" * 65)
print("SUPPLYCHAIN 360 - FORECASTING QUALITY AUDIT")
print("=" * 65)

metrics = pd.read_csv(metrics_file)
forecasts = pd.read_csv(forecasts_file)

# 1. Basic dimensions

print("\n1. DATASET DIMENSIONS")

print("Metric records:", len(metrics))
print("Forecast records:", len(forecasts))

print("Unique products:", metrics["product_card_id"].nunique())
print("Unique models:", metrics["model"].nunique())

# 2. Missing values

print("\n2. MISSING VALUES IN METRICS")

print(metrics.isna().sum())

# 3. Invalid numerical values

print("\n3. INVALID METRIC VALUES")

numeric_columns = ["MAE", "RMSE", "WAPE_Percent"]

for column in numeric_columns:

    values = pd.to_numeric(
        metrics[column],
        errors="coerce"
    )

    print(
        column,
        "| NaN:",
        values.isna().sum(),
        "| Infinite:",
        np.isinf(values).sum()
    )

# 4. Model coverage

print("\n4. MODEL COVERAGE")

coverage = (
    metrics.groupby("product_card_id")["model"]
    .nunique()
    .reset_index(name="models_available")
)

print(coverage.to_string(index=False))

print(
    "\nProducts with all three models:",
    (coverage["models_available"] == 3).sum()
)

# 5. Missing WAPE by product

print("\n5. PRODUCTS WITH MISSING WAPE")

missing_wape = metrics[
    metrics["WAPE_Percent"].isna()
]

if missing_wape.empty:
    print("No missing WAPE values.")
else:
    print(missing_wape.to_string(index=False))

# 6. Zero actual demand during test

print("\n6. ZERO-DEMAND TEST PRODUCTS")

actual_summary = (
    forecasts.groupby("product_card_id")
    .agg(
        actual_total=("actual_demand", "sum"),
        actual_nonzero_weeks=("actual_demand", lambda x: (x > 0).sum()),
        test_weeks=("actual_demand", "count")
    )
    .reset_index()
)

zero_test = actual_summary[
    actual_summary["actual_total"] == 0
]

if zero_test.empty:
    print("No products have zero total test demand.")
else:
    print(zero_test.to_string(index=False))

# 7. Invalid forecasts

print("\n7. INVALID FORECAST VALUES")

print(
    "NaN predictions:",
    forecasts["predicted_demand"].isna().sum()
)

print(
    "Infinite predictions:",
    np.isinf(forecasts["predicted_demand"]).sum()
)

print(
    "Negative predictions:",
    (forecasts["predicted_demand"] < 0).sum()
)

# 8. Product-level best model coverage

print("\n8. BEST MODEL COVERAGE")

valid_metrics = metrics.dropna(
    subset=["WAPE_Percent"]
)

best_models = (
    valid_metrics.sort_values("WAPE_Percent")
    .groupby("product_card_id")
    .first()
    .reset_index()
)

print("Products with selected models:", len(best_models))

print(
    best_models[
        [
            "product_card_id",
            "product_name",
            "model",
            "WAPE_Percent"
        ]
    ].to_string(index=False)
)

# 9. Overall summary

print("\n9. FINAL AUDIT STATUS")

print("Products expected: 20")
print("Products evaluated:", metrics["product_card_id"].nunique())

print(
    "Complete model evaluations:",
    (coverage["models_available"] == 3).sum()
)

print("Products with best model:", len(best_models))

print("\nFORECASTING QUALITY AUDIT COMPLETED")