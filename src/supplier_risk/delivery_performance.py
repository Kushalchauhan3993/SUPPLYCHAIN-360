from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# SUPPLYCHAIN 360 - DELIVERY PERFORMANCE ANALYSIS
# MODULE 6: SUPPLIER RISK ANALYSIS
# ============================================================

print("=" * 70)
print("SUPPLYCHAIN 360 - DELIVERY PERFORMANCE ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "processed" / "supplychain_cleaned.csv"
)

OUTPUT_DIR = ROOT / "reports" / "supplier_risk"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Original records:", len(df))

# ------------------------------------------------------------
# 3. FILTER STUDY PERIOD
# ------------------------------------------------------------

DATE_COL = "order_date_(dateorders)"

df[DATE_COL] = pd.to_datetime(
    df[DATE_COL],
    errors="coerce"
)

df = df.dropna(subset=[DATE_COL])

df = df[
    (df[DATE_COL] >= "2015-01-01")
    & (df[DATE_COL] < "2017-10-01")
].copy()

print("Study-period records:", len(df))

# ------------------------------------------------------------
# 4. DATA VALIDATION
# ------------------------------------------------------------

required_columns = [
    "delivery_status",
    "late_delivery_risk",
    "shipping_mode",
    "order_region",
    "category_name",
    "order_id"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\nDataset validation completed.")

# ------------------------------------------------------------
# 5. DELIVERY STATUS AUDIT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DELIVERY STATUS DISTRIBUTION")
print("=" * 70)

df["delivery_status"] = (
    df["delivery_status"]
    .astype(str)
    .str.strip()
)

status_summary = (
    df["delivery_status"]
    .value_counts(dropna=False)
    .reset_index()
)

status_summary.columns = [
    "delivery_status",
    "order_lines"
]

status_summary["percentage"] = (
    status_summary["order_lines"]
    / status_summary["order_lines"].sum()
    * 100
).round(2)

print(status_summary.to_string(index=False))

status_summary.to_csv(
    OUTPUT_DIR / "delivery_status_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 6. OVERALL DELIVERY PERFORMANCE
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("OVERALL DELIVERY PERFORMANCE")
print("=" * 70)

# Use delivery status to identify actual recorded delivery outcomes.
# Shipping canceled records are excluded from delivery performance.

status_normalized = (
    df["delivery_status"]
    .str.lower()
    .str.strip()
)

df["delivery_outcome"] = np.select(
    [
        status_normalized.str.contains("late", na=False),
        status_normalized.str.contains("advance", na=False),
        status_normalized.str.contains("on time", na=False),
        status_normalized.str.contains("cancel", na=False)
    ],
    [
        "Late",
        "Early",
        "On Time",
        "Cancelled"
    ],
    default="Other"
)

delivered = df[
    df["delivery_outcome"].isin(
        ["Late", "Early", "On Time"]
    )
].copy()

total_delivered = len(delivered)

late_deliveries = (
    delivered["delivery_outcome"] == "Late"
).sum()

early_deliveries = (
    delivered["delivery_outcome"] == "Early"
).sum()

on_time_deliveries = (
    delivered["delivery_outcome"] == "On Time"
).sum()

late_percentage = (
    late_deliveries / total_delivered * 100
    if total_delivered else 0
)

on_time_percentage = (
    (early_deliveries + on_time_deliveries)
    / total_delivered * 100
    if total_delivered else 0
)

overall_summary = pd.DataFrame(
    {
        "metric": [
            "Total study-period records",
            "Delivered records",
            "Late deliveries",
            "Early deliveries",
            "On-time deliveries",
            "Late delivery percentage",
            "On-time or early percentage"
        ],
        "value": [
            len(df),
            total_delivered,
            late_deliveries,
            early_deliveries,
            on_time_deliveries,
            round(late_percentage, 2),
            round(on_time_percentage, 2)
        ]
    }
)

print(overall_summary.to_string(index=False))

overall_summary.to_csv(
    OUTPUT_DIR / "overall_delivery_performance.csv",
    index=False
)

# ------------------------------------------------------------
# 7. SHIPPING MODE ANALYSIS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DELIVERY PERFORMANCE BY SHIPPING MODE")
print("=" * 70)

shipping_analysis = (
    delivered.groupby("shipping_mode")
    .agg(
        total_deliveries=("order_id", "count"),
        late_deliveries=(
            "delivery_outcome",
            lambda x: (x == "Late").sum()
        ),
        early_deliveries=(
            "delivery_outcome",
            lambda x: (x == "Early").sum()
        ),
        on_time_deliveries=(
            "delivery_outcome",
            lambda x: (x == "On Time").sum()
        )
    )
    .reset_index()
)

shipping_analysis["late_percentage"] = (
    shipping_analysis["late_deliveries"]
    / shipping_analysis["total_deliveries"]
    * 100
).round(2)

shipping_analysis["on_time_percentage"] = (
    (
        shipping_analysis["early_deliveries"]
        + shipping_analysis["on_time_deliveries"]
    )
    / shipping_analysis["total_deliveries"]
    * 100
).round(2)

shipping_analysis = shipping_analysis.sort_values(
    "late_percentage",
    ascending=False
)

print(shipping_analysis.to_string(index=False))

shipping_analysis.to_csv(
    OUTPUT_DIR / "shipping_mode_performance.csv",
    index=False
)

# ------------------------------------------------------------
# 8. REGIONAL DELIVERY ANALYSIS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DELIVERY PERFORMANCE BY REGION")
print("=" * 70)

regional_analysis = (
    delivered.groupby("order_region")
    .agg(
        total_deliveries=("order_id", "count"),
        late_deliveries=(
            "delivery_outcome",
            lambda x: (x == "Late").sum()
        ),
        early_deliveries=(
            "delivery_outcome",
            lambda x: (x == "Early").sum()
        ),
        on_time_deliveries=(
            "delivery_outcome",
            lambda x: (x == "On Time").sum()
        )
    )
    .reset_index()
)

regional_analysis["late_percentage"] = (
    regional_analysis["late_deliveries"]
    / regional_analysis["total_deliveries"]
    * 100
).round(2)

regional_analysis["on_time_percentage"] = (
    (
        regional_analysis["early_deliveries"]
        + regional_analysis["on_time_deliveries"]
    )
    / regional_analysis["total_deliveries"]
    * 100
).round(2)

regional_analysis = regional_analysis.sort_values(
    "late_percentage",
    ascending=False
)

print(regional_analysis.to_string(index=False))

regional_analysis.to_csv(
    OUTPUT_DIR / "regional_delivery_performance.csv",
    index=False
)

# ------------------------------------------------------------
# 9. CATEGORY DELIVERY ANALYSIS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DELIVERY PERFORMANCE BY PRODUCT CATEGORY")
print("=" * 70)

category_analysis = (
    delivered.groupby("category_name")
    .agg(
        total_deliveries=("order_id", "count"),
        late_deliveries=(
            "delivery_outcome",
            lambda x: (x == "Late").sum()
        ),
        early_deliveries=(
            "delivery_outcome",
            lambda x: (x == "Early").sum()
        ),
        on_time_deliveries=(
            "delivery_outcome",
            lambda x: (x == "On Time").sum()
        )
    )
    .reset_index()
)

category_analysis["late_percentage"] = (
    category_analysis["late_deliveries"]
    / category_analysis["total_deliveries"]
    * 100
).round(2)

category_analysis = category_analysis.sort_values(
    "late_percentage",
    ascending=False
)

print(category_analysis.head(15).to_string(index=False))

category_analysis.to_csv(
    OUTPUT_DIR / "category_delivery_performance.csv",
    index=False
)

# ------------------------------------------------------------
# 10. LATE DELIVERY RISK AUDIT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("LATE DELIVERY RISK DISTRIBUTION")
print("=" * 70)

df["late_delivery_risk"] = pd.to_numeric(
    df["late_delivery_risk"],
    errors="coerce"
)

risk_summary = (
    df["late_delivery_risk"]
    .value_counts(dropna=False)
    .sort_index()
    .reset_index()
)

risk_summary.columns = [
    "late_delivery_risk",
    "order_lines"
]

risk_summary["percentage"] = (
    risk_summary["order_lines"]
    / risk_summary["order_lines"].sum()
    * 100
).round(2)

print(risk_summary.to_string(index=False))

risk_summary.to_csv(
    OUTPUT_DIR / "late_delivery_risk_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 11. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DELIVERY PERFORMANCE ANALYSIS COMPLETED")
print("=" * 70)

print("Study-period records:", len(df))
print("Delivered records:", total_delivered)
print("Late deliveries:", late_deliveries)
print("Late delivery rate:", round(late_percentage, 2), "%")

print("\nReports generated:")

reports = [
    "delivery_status_summary.csv",
    "overall_delivery_performance.csv",
    "shipping_mode_performance.csv",
    "regional_delivery_performance.csv",
    "category_delivery_performance.csv",
    "late_delivery_risk_summary.csv"
]

for report in reports:
    print("-", report)

print("\nOutput directory:", OUTPUT_DIR)

print("=" * 70)