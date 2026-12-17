import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "supplychain_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
print("Loading supply chain dataset...")
df = pd.read_csv(DATA_PATH)

# Convert order date
date_col = "order_date_(dateorders)"
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

# Remove rows with invalid dates
df = df.dropna(subset=[date_col])

print("\nDATE COVERAGE")
print("First order date:", df[date_col].min())
print("Last order date: ", df[date_col].max())
print("Total records:   ", len(df))

# Daily analysis
daily = (
    df.groupby(df[date_col].dt.date)
    .agg(
        order_lines=("order_id", "size"),
        unique_orders=("order_id", "nunique"),
        units_sold=("order_item_quantity", "sum")
    )
    .reset_index()
)

# Monthly analysis
df["month"] = df[date_col].dt.to_period("M").astype(str)

monthly = (
    df.groupby("month")
    .agg(
        order_lines=("order_id", "size"),
        unique_orders=("order_id", "nunique"),
        units_sold=("order_item_quantity", "sum"),
        revenue=("sales", "sum")
    )
    .reset_index()
)

print("\nMONTHLY DATA COVERAGE")
print(monthly.to_string(index=False))

# Save reports
monthly.to_csv(
    OUTPUT_DIR / "date_completeness_monthly.csv",
    index=False
)

daily.to_csv(
    OUTPUT_DIR / "date_completeness_daily.csv",
    index=False
)

print("\nReports saved successfully!")
print("Location:", OUTPUT_DIR)