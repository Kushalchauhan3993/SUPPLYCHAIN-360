import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    wape = np.sum(np.abs(actual - predicted)) / np.sum(np.abs(actual)) * 100
    return mae, rmse, wape


def create_features(data):
    features = pd.DataFrame(index=data.index)

    features["lag_1"] = data.shift(1)
    features["lag_7"] = data.shift(7)
    features["lag_14"] = data.shift(14)
    features["lag_28"] = data.shift(28)

    features["rolling_mean_7"] = data.shift(1).rolling(7).mean()
    features["rolling_mean_14"] = data.shift(1).rolling(14).mean()
    features["rolling_mean_28"] = data.shift(1).rolling(28).mean()

    features["day_of_week"] = data.index.dayofweek
    features["month"] = data.index.month
    features["is_weekend"] = (data.index.dayofweek >= 5).astype(int)

    return features


print("\nLoading demand dataset...")

df = pd.read_csv(
    "data/processed/daily_demand.csv",
    parse_dates=["date"]
)

df = df.sort_values("date").set_index("date")
series = df["total_demand"].asfreq("D")

if series.isna().any():
    raise ValueError("Demand series contains missing dates or values.")

folds = [
    "2016-09-30",
    "2016-12-31",
    "2017-03-31",
    "2017-06-30"
]

results = []

print("Dataset loaded:", len(series), "days")
print("\nStarting fair model comparison...")


for fold_number, cutoff in enumerate(folds, start=1):

    cutoff = pd.Timestamp(cutoff)

    train = series.loc[:cutoff]

    test_start = cutoff + pd.Timedelta(days=1)
    test_end = cutoff + pd.Timedelta(days=30)

    test = series.loc[test_start:test_end]

    print("\n" + "=" * 45)
    print("FOLD", fold_number)
    print("=" * 45)

    print("Training days:", len(train))
    print("Testing days:", len(test))

    if len(test) != 30:
        print("Skipping incomplete fold.")
        continue

    # SES: fixed-origin 30-day forecast
    print("\nTraining SES...")

    ses_model = SimpleExpSmoothing(
        train,
        initialization_method="estimated"
    ).fit()

    ses_predictions = ses_model.forecast(30)

    mae, rmse, wape = calculate_metrics(
        test.values,
        ses_predictions.values
    )

    results.append({
        "Fold": fold_number,
        "Model": "SES",
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_Percent": wape
    })

    print("SES WAPE:", round(wape, 2), "%")

    # XGBoost training
    print("\nTraining XGBoost...")

    train_features = create_features(train)

    training_data = train_features.copy()
    training_data["target"] = train

    training_data = training_data.dropna()

    X_train = training_data.drop(columns=["target"])
    y_train = training_data["target"]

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

    model.fit(X_train, y_train)

    # Recursive 30-day forecast
    history = train.copy()
    predictions = []

    print("Generating XGBoost forecasts...")

    for forecast_date in test.index:

        features = create_features(history)

        latest_features = features.iloc[[-1]]

        prediction = model.predict(latest_features)[0]
        prediction = max(0, prediction)

        predictions.append(prediction)

        history.loc[forecast_date] = prediction

    mae, rmse, wape = calculate_metrics(
        test.values,
        np.array(predictions)
    )

    results.append({
        "Fold": fold_number,
        "Model": "XGBoost",
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_Percent": wape
    })

    print("XGBoost WAPE:", round(wape, 2), "%")


# Display results
results_df = pd.DataFrame(results)

print("\nFOLD-WISE PERFORMANCE")
print(results_df.round(2).to_string(index=False))

summary = results_df.groupby("Model").agg(
    Average_MAE=("MAE", "mean"),
    Average_RMSE=("RMSE", "mean"),
    Average_WAPE=("WAPE_Percent", "mean"),
    WAPE_Std=("WAPE_Percent", "std")
).sort_values("Average_WAPE")

print("\nFINAL MODEL COMPARISON")
print(summary.round(2).to_string())


# Save reports
results_df.to_csv(
    "reports/forecasting/fair_model_comparison_folds.csv",
    index=False
)

summary.to_csv(
    "reports/forecasting/fair_model_comparison_summary.csv"
)

print("\nComparison completed successfully!")
print("Reports saved in reports/forecasting/")