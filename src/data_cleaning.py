import pandas as pd
import numpy as np
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_PATH = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed")

os.makedirs(PROCESSED_PATH, exist_ok=True)

INPUT_FILE = os.path.join(
    RAW_PATH, "DataCoSupplyChainDataset.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_PATH, "supplychain_cleaned.csv"
)

print("=" * 60)
print("SUPPLYCHAIN 360 - DATA CLEANING")
print("=" * 60)

# 1. Load dataset
df = pd.read_csv(
    INPUT_FILE,
    encoding="latin1",
    low_memory=False
)

print("\nOriginal dataset:", df.shape)

# 2. Standardise column names
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# 3. Remove exact duplicate rows
duplicate_count = df.duplicated().sum()

print("Exact duplicate rows:", duplicate_count)

df = df.drop_duplicates().copy()

# 4. Remove unnecessary personal information
sensitive_columns = [
    "customer_email",
    "customer_fname",
    "customer_lname",
    "customer_password",
    "customer_street",
    "customer_zipcode",
    "customer_id"
]

existing_sensitive = [
    col for col in sensitive_columns if col in df.columns
]

df = df.drop(columns=existing_sensitive)

print("Personal information columns removed:", existing_sensitive)

# 5. Convert date columns
date_columns = [
    "order_date",
    "shipping_date"
]

for col in date_columns:
    if col in df.columns:
        df[col] = pd.to_datetime(
            df[col],
            errors="coerce"
        )

# 6. Convert numerical columns
numeric_columns = [
    "order_item_quantity",
    "order_item_product_price",
    "sales",
    "order_item_discount",
    "order_item_profit_ratio",
    "benefit_per_order",
    "days_for_shipping_real",
    "days_for_shipment_scheduled"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

# 7. Missing value report
missing_report = pd.DataFrame({
    "missing_count": df.isnull().sum(),
    "missing_percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

print("\nMissing value report:")
print(missing_report[missing_report["missing_count"] > 0])

# 8. Validate important business fields
if "order_item_quantity" in df.columns:
    invalid_quantity = (df["order_item_quantity"] <= 0).sum()
    print("\nInvalid quantities:", invalid_quantity)

if "sales" in df.columns:
    invalid_sales = (df["sales"] < 0).sum()
    print("Negative sales records:", invalid_sales)

# 9. Save cleaned dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nFinal dataset shape:", df.shape)
print("Cleaned dataset saved to:", OUTPUT_FILE)

print("\nDATA CLEANING COMPLETED")