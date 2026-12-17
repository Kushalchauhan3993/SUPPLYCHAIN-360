# ================================================================
# SUPPLYCHAIN 360 - EXPLORATORY DATA ANALYSIS
# ================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ================================================================
# 1. PROJECT PATHS
# ================================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "supplychain_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "reports" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("          SUPPLYCHAIN 360 - EXPLORATORY DATA ANALYSIS")
print("=" * 65)


# ================================================================
# 2. LOAD DATASET
# ================================================================

print("\n[1] Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ================================================================
# 3. DATA PREPARATION
# ================================================================

print("\n[2] Preparing data...")

# Actual date column in the cleaned dataset
DATE_COL = "order_date_(dateorders)"

# Convert date column
df[DATE_COL] = pd.to_datetime(
    df[DATE_COL],
    errors="coerce"
)

# Convert numerical columns
numeric_columns = [
    "sales",
    "order_item_quantity",
    "order_id",
    "product_card_id",
    "days_for_shipping_(real)",
    "days_for_shipment_(scheduled)",
    "late_delivery_risk"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Check missing values in essential analysis columns
required_columns = [
    DATE_COL,
    "sales",
    "order_item_quantity"
]

missing_before = len(df)

df = df.dropna(subset=required_columns).copy()

print("Rows excluded due to missing essential values:",
      missing_before - len(df))

print("Rows available for analysis:", len(df))


# ================================================================
# 4. OVERALL BUSINESS PERFORMANCE
# ================================================================

print("\n" + "=" * 65)
print("OVERALL BUSINESS PERFORMANCE")
print("=" * 65)

total_revenue = df["sales"].sum()

average_sales = df["sales"].mean()

total_orders = df["order_id"].nunique()

unique_products = df["product_card_id"].nunique()

total_categories = df["category_name"].nunique()

total_units = df["order_item_quantity"].sum()

business_summary = pd.DataFrame({
    "Metric": [
        "Total Revenue",
        "Average Sales",
        "Total Orders",
        "Unique Products",
        "Product Categories",
        "Total Units Sold"
    ],

    "Value": [
        total_revenue,
        average_sales,
        total_orders,
        unique_products,
        total_categories,
        total_units
    ]
})

print(f"Total Revenue:       ${total_revenue:,.2f}")
print(f"Average Sales:       ${average_sales:,.2f}")
print(f"Total Orders:        {total_orders:,}")
print(f"Unique Products:     {unique_products:,}")
print(f"Product Categories:  {total_categories:,}")
print(f"Total Units Sold:    {total_units:,.0f}")

business_summary.to_csv(
    OUTPUT_DIR / "business_summary.csv",
    index=False
)


# ================================================================
# 5. TOP 10 PRODUCTS BY REVENUE
# ================================================================

print("\n[3] TOP 10 PRODUCTS BY REVENUE")

top_products = (
    df.groupby("product_name")
    .agg(
        total_revenue=("sales", "sum"),
        units_sold=("order_item_quantity", "sum"),
        order_lines=("order_id", "size")
    )
    .sort_values("total_revenue", ascending=False)
    .head(10)
)

print(top_products)

top_products.to_csv(
    OUTPUT_DIR / "top_10_products.csv"
)

plt.figure(figsize=(12, 6))

top_products["total_revenue"].sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Products by Revenue")
plt.xlabel("Revenue ($)")
plt.ylabel("Product")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "top_10_products.png",
    dpi=300
)

plt.close()


# ================================================================
# 6. TOP 10 PRODUCTS BY QUANTITY SOLD
# ================================================================

print("\n[4] TOP 10 PRODUCTS BY QUANTITY SOLD")

top_quantity = (
    df.groupby("product_name")["order_item_quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print(top_quantity)

top_quantity.to_csv(
    OUTPUT_DIR / "top_10_products_quantity.csv"
)

plt.figure(figsize=(12, 6))

top_quantity.sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Products by Quantity Sold")
plt.xlabel("Units Sold")
plt.ylabel("Product")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "top_10_products_quantity.png",
    dpi=300
)

plt.close()


# ================================================================
# 7. CATEGORY PERFORMANCE
# ================================================================

print("\n[5] CATEGORY PERFORMANCE")

category_performance = (
    df.groupby("category_name")
    .agg(
        revenue=("sales", "sum"),
        quantity=("order_item_quantity", "sum"),
        orders=("order_id", "nunique")
    )
    .sort_values("revenue", ascending=False)
)

print(category_performance)

category_performance.to_csv(
    OUTPUT_DIR / "category_performance.csv"
)

plt.figure(figsize=(13, 8))

category_performance["revenue"].sort_values().plot(
    kind="barh"
)

plt.title("Revenue by Product Category")
plt.xlabel("Revenue ($)")
plt.ylabel("Category")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "category_sales.png",
    dpi=300
)

plt.close()


# ================================================================
# 8. MONTHLY SALES ANALYSIS
# ================================================================

print("\n[6] MONTHLY SALES ANALYSIS")

monthly_sales = (
    df.set_index(DATE_COL)
    .resample("MS")
    .agg(
        revenue=("sales", "sum"),
        quantity=("order_item_quantity", "sum"),
        order_lines=("order_id", "size")
    )
)

print(monthly_sales)

monthly_sales.to_csv(
    OUTPUT_DIR / "monthly_sales.csv"
)

plt.figure(figsize=(14, 6))

plt.plot(
    monthly_sales.index,
    monthly_sales["revenue"],
    marker="o"
)

plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_revenue.png",
    dpi=300
)

plt.close()


# ================================================================
# 9. REGIONAL SALES ANALYSIS
# ================================================================

print("\n[7] REGIONAL SALES ANALYSIS")

regional_sales = (
    df.groupby("order_region")
    .agg(
        revenue=("sales", "sum"),
        quantity=("order_item_quantity", "sum"),
        orders=("order_id", "nunique")
    )
    .sort_values("revenue", ascending=False)
)

print(regional_sales)

regional_sales.to_csv(
    OUTPUT_DIR / "regional_sales.csv"
)

plt.figure(figsize=(12, 8))

regional_sales["revenue"].sort_values().plot(
    kind="barh"
)

plt.title("Revenue by Region")
plt.xlabel("Revenue ($)")
plt.ylabel("Region")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "regional_sales.png",
    dpi=300
)

plt.close()


# ================================================================
# 10. SHIPPING PERFORMANCE
# ================================================================

print("\n[8] SHIPPING PERFORMANCE")

shipping_performance = (
    df.groupby("delivery_status")
    .agg(
        total_orders=("order_id", "nunique"),
        avg_actual_shipping_days=(
            "days_for_shipping_(real)", "mean"
        ),
        avg_scheduled_shipping_days=(
            "days_for_shipment_(scheduled)", "mean"
        ),
        late_delivery_risk=("late_delivery_risk", "mean")
    )
    .reset_index()
)

# Convert late delivery risk to percentage
shipping_performance["late_delivery_risk"] *= 100

print(shipping_performance)

shipping_performance.to_csv(
    OUTPUT_DIR / "shipping_performance.csv",
    index=False
)

plt.figure(figsize=(12, 6))

plt.bar(
    shipping_performance["delivery_status"],
    shipping_performance["total_orders"]
)

plt.title("Orders by Delivery Status")
plt.xlabel("Delivery Status")
plt.ylabel("Number of Orders")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shipping_performance.png",
    dpi=300
)

plt.close()


# ================================================================
# 11. FINAL REPORT
# ================================================================

print("\n" + "=" * 65)
print("EDA ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nGenerated reports and visualisations:")

for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print(" -", file.name)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nSUPPLYCHAIN 360 - EDA FINISHED")
print("=" * 65)