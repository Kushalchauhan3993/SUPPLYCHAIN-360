import pandas as pd
import numpy as np
import os

# =====================================================
# 1. CONFIGURATION
# =====================================================

INPUT_FILE = "data/processed/supplychain_cleaned.csv"

OUTPUT_DIR = "reports/product_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n" + "=" * 60)
print("SUPPLYCHAIN 360 - PRODUCT DEMAND ANALYSIS")
print("=" * 60)


# =====================================================
# 2. LOAD DATA
# =====================================================

print("\nLoading cleaned dataset...")

df = pd.read_csv(INPUT_FILE)

date_col = "order_date_(dateorders)"

required_columns = [
    date_col,
    "product_card_id",
    "product_name",
    "category_name",
    "order_item_quantity"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

df["order_item_quantity"] = pd.to_numeric(
    df["order_item_quantity"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        date_col,
        "product_card_id",
        "order_item_quantity"
    ]
)

print("Dataset loaded:", len(df), "rows")


# =====================================================
# 3. FILTER VALID ANALYSIS PERIOD
# =====================================================

print("\nFiltering analysis period...")

START_DATE = "2015-01-01"
END_DATE = "2017-09-30"

df = df[
    (df[date_col] >= START_DATE) &
    (df[date_col] < "2017-10-01")
].copy()

print("Analysis start:", START_DATE)
print("Analysis end:", END_DATE)
print("Records:", len(df))


# =====================================================
# 4. PRODUCT-LEVEL SUMMARY
# =====================================================

print("\nCalculating product-level demand...")

product_summary = (
    df.groupby("product_card_id")
    .agg(
        product_name=("product_name", "first"),
        category_name=("category_name", "first"),
        total_units_sold=("order_item_quantity", "sum"),
        total_order_lines=("order_item_quantity", "count"),
        average_quantity_per_line=("order_item_quantity", "mean"),
        first_sale_date=(date_col, "min"),
        last_sale_date=(date_col, "max")
    )
    .reset_index()
)

product_summary = product_summary.sort_values(
    "total_units_sold",
    ascending=False
)

product_summary.to_csv(
    f"{OUTPUT_DIR}/product_demand_summary.csv",
    index=False
)

print("\nPRODUCT SUMMARY")
print("Unique products:", len(product_summary))
print("Total units sold:", product_summary["total_units_sold"].sum())


# =====================================================
# 5. TOP 20 PRODUCTS
# =====================================================

print("\nIdentifying top 20 products...")

top_20 = product_summary.head(20).copy()

top_20.to_csv(
    f"{OUTPUT_DIR}/top_20_products.csv",
    index=False
)

print("\nTOP 20 PRODUCTS BY UNITS SOLD")

print(
    top_20[
        [
            "product_card_id",
            "product_name",
            "total_units_sold",
            "total_order_lines"
        ]
    ].to_string(index=False)
)


# =====================================================
# 6. WEEKLY PRODUCT DEMAND
# =====================================================

print("\nPreparing weekly product demand...")

weekly = (
    df.groupby(
        [
            "product_card_id",
            pd.Grouper(key=date_col, freq="W-SUN")
        ]
    )["order_item_quantity"]
    .sum()
    .reset_index()
)

weekly.rename(
    columns={
        date_col: "week_ending",
        "order_item_quantity": "weekly_demand"
    },
    inplace=True
)

# Keep only top 20 products

top_ids = top_20["product_card_id"].tolist()

weekly_top20 = weekly[
    weekly["product_card_id"].isin(top_ids)
].copy()

weekly_top20.to_csv(
    f"{OUTPUT_DIR}/top_20_weekly_demand_long.csv",
    index=False
)


# =====================================================
# 7. CREATE COMPLETE WEEKLY DEMAND MATRIX
# =====================================================

print("\nCreating weekly demand matrix...")

all_weeks = pd.date_range(
    start="2015-01-04",
    end="2017-10-01",
    freq="W-SUN"
)

demand_matrix = (
    weekly_top20.pivot(
        index="week_ending",
        columns="product_card_id",
        values="weekly_demand"
    )
    .reindex(all_weeks)
    .fillna(0)
)

demand_matrix.index.name = "week_ending"

demand_matrix.to_csv(
    f"{OUTPUT_DIR}/top_20_weekly_demand_matrix.csv"
)


# =====================================================
# 8. DEMAND INTERMITTENCY ANALYSIS
# =====================================================

print("\nCalculating demand intermittency...")

intermittency = []

for product_id in top_ids:

    product_demand = demand_matrix[product_id]

    total_weeks = len(product_demand)

    active_weeks = int((product_demand > 0).sum())

    zero_weeks = total_weeks - active_weeks

    zero_week_percentage = (
        zero_weeks / total_weeks
    ) * 100

    average_demand = product_demand.mean()

    average_active_demand = (
        product_demand[product_demand > 0].mean()
        if active_weeks > 0 else 0
    )

    intermittency.append({
        "product_card_id": product_id,
        "total_weeks": total_weeks,
        "active_weeks": active_weeks,
        "zero_demand_weeks": zero_weeks,
        "zero_week_percentage": zero_week_percentage,
        "average_weekly_demand": average_demand,
        "average_demand_when_active": average_active_demand
    })


intermittency_df = pd.DataFrame(intermittency)

intermittency_df = intermittency_df.merge(
    top_20[
        ["product_card_id", "product_name"]
    ],
    on="product_card_id",
    how="left"
)

intermittency_df.to_csv(
    f"{OUTPUT_DIR}/product_intermittency_analysis.csv",
    index=False
)


# =====================================================
# 9. CATEGORY-LEVEL DEMAND
# =====================================================

print("\nCalculating category demand...")

category_summary = (
    df.groupby("category_name")
    .agg(
        total_units_sold=("order_item_quantity", "sum"),
        total_order_lines=("order_item_quantity", "count"),
        unique_products=("product_card_id", "nunique")
    )
    .reset_index()
    .sort_values("total_units_sold", ascending=False)
)

category_summary.to_csv(
    f"{OUTPUT_DIR}/category_demand_summary.csv",
    index=False
)

print("\nTOP 10 CATEGORIES")

print(
    category_summary.head(10).to_string(index=False)
)


# =====================================================
# 10. FINAL REPORT
# =====================================================

print("\n" + "=" * 60)
print("PRODUCT DEMAND ANALYSIS COMPLETED")
print("=" * 60)

print("\nTOP 20 PRODUCT INTERMITTENCY")

print(
    intermittency_df[
        [
            "product_name",
            "active_weeks",
            "zero_week_percentage",
            "average_weekly_demand"
        ]
    ].round(2).to_string(index=False)
)

print("\nREPORTS GENERATED:")

for file in os.listdir(OUTPUT_DIR):
    print("-", file)

print("\nOutput directory:", OUTPUT_DIR)