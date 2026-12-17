import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "supplychain_cleaned.csv"
)

OUTPUT_DIR = BASE_DIR / "reports" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

date_col = "order_date_(dateorders)"

df[date_col] = pd.to_datetime(
    df[date_col],
    errors="coerce"
)

df = df.dropna(subset=[date_col])

df["month"] = df[date_col].dt.to_period("M").astype(str)
df["day"] = df[date_col].dt.date

# Focus on September 2017 to January 2018
recent = df[df["month"] >= "2017-09"].copy()

# Monthly date coverage
monthly = (
    recent.groupby("month")
    .agg(
        first_date=(date_col, "min"),
        last_date=(date_col, "max"),
        active_days=("day", "nunique"),
        order_lines=("order_id", "size"),
        unique_orders=("order_id", "nunique"),
        units_sold=("order_item_quantity", "sum"),
        revenue=("sales", "sum")
    )
    .reset_index()
)

print("\nMONTHLY DATE COVERAGE")
print(monthly.to_string(index=False))

# Daily transaction pattern
daily = (
    recent.groupby(["month", "day"])
    .agg(
        order_lines=("order_id", "size"),
        unique_orders=("order_id", "nunique"),
        units_sold=("order_item_quantity", "sum")
    )
    .reset_index()
)

print("\nDAILY TRANSACTION SAMPLE")
print(daily.tail(30).to_string(index=False))

# Quantity distribution
print("\nQUANTITY DISTRIBUTION BY MONTH")

quantity = (
    recent.groupby("month")["order_item_quantity"]
    .describe()
)

print(quantity.to_string())

# Save reports
monthly.to_csv(
    OUTPUT_DIR / "data_shift_monthly.csv",
    index=False
)

daily.to_csv(
    OUTPUT_DIR / "data_shift_daily.csv",
    index=False
)

print("\nInvestigation reports saved successfully.")