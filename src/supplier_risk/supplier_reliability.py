from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# SUPPLYCHAIN 360 - SUPPLIER RELIABILITY ENGINE
# ============================================================

print("=" * 70)
print("SUPPLYCHAIN 360 - SUPPLIER RELIABILITY ENGINE")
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

RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

df["order_date_(dateorders)"] = pd.to_datetime(
    df["order_date_(dateorders)"],
    errors="coerce"
)

df = df.dropna(
    subset=["order_date_(dateorders)"]
)

df = df[
    (df["order_date_(dateorders)"] >= "2015-01-01")
    & (df["order_date_(dateorders)"] < "2017-10-01")
].copy()

print("Study-period records:", len(df))

# ------------------------------------------------------------
# 3. CREATE PRODUCT MASTER
# ------------------------------------------------------------

print("\nPreparing product master...")

products = (
    df.groupby("product_card_id")
    .agg(
        product_name=("product_name", "first"),
        category_name=("category_name", "first"),
        total_revenue=("sales", "sum"),
        total_units=("order_item_quantity", "sum")
    )
    .reset_index()
)

print("Unique products:", len(products))

# ------------------------------------------------------------
# 4. GENERATE SIMULATED SUPPLIER MASTER
# ------------------------------------------------------------

print("\nGenerating simulated supplier network...")

SUPPLIER_COUNT = 15

supplier_ids = [
    f"SUP-{i:03d}"
    for i in range(1, SUPPLIER_COUNT + 1)
]

supplier_master = pd.DataFrame({
    "supplier_id": supplier_ids,
    "supplier_name": [
        f"Supplier {i:02d}"
        for i in range(1, SUPPLIER_COUNT + 1)
    ],
    "region": rng.choice(
        [
            "North America",
            "Europe",
            "Asia",
            "South America"
        ],
        size=SUPPLIER_COUNT
    ),
    "contracted_lead_time_days": rng.integers(
        7, 31, size=SUPPLIER_COUNT
    ),
    "simulated_reliability": rng.uniform(
        0.75, 0.99, size=SUPPLIER_COUNT
    ),
    "simulated_capacity": rng.integers(
        10000, 100001, size=SUPPLIER_COUNT
    )
})

supplier_master["simulated_reliability"] = (
    supplier_master["simulated_reliability"] * 100
).round(2)

supplier_master["simulation_flag"] = True

print("Simulated suppliers created:", len(supplier_master))

# ------------------------------------------------------------
# 5. ASSIGN SUPPLIERS TO PRODUCTS
# ------------------------------------------------------------

print("\nAssigning suppliers to products...")

# Each product gets one primary supplier.
# Assignments are simulated, not observed in DataCo.

products["supplier_id"] = rng.choice(
    supplier_ids,
    size=len(products)
)

supplier_assignments = products.merge(
    supplier_master,
    on="supplier_id",
    how="left"
)

supplier_assignments.to_csv(
    OUTPUT_DIR / "supplier_product_assignments.csv",
    index=False
)

# ------------------------------------------------------------
# 6. SIMULATE SUPPLIER PERFORMANCE
# ------------------------------------------------------------

print("\nSimulating supplier delivery performance...")

# Simulated performance observations.
# These values do not represent actual historical supplier outcomes.

supplier_performance = supplier_master[
    [
        "supplier_id",
        "supplier_name",
        "region",
        "contracted_lead_time_days",
        "simulated_reliability",
        "simulated_capacity"
    ]
].copy()

supplier_performance["total_simulated_orders"] = rng.integers(
    100, 1001, size=SUPPLIER_COUNT
)

supplier_performance["simulated_on_time_orders"] = (
    supplier_performance["total_simulated_orders"]
    * supplier_performance["simulated_reliability"]
    / 100
).round().astype(int)

supplier_performance["simulated_late_orders"] = (
    supplier_performance["total_simulated_orders"]
    - supplier_performance["simulated_on_time_orders"]
)

supplier_performance["simulated_on_time_rate"] = (
    supplier_performance["simulated_on_time_orders"]
    / supplier_performance["total_simulated_orders"]
    * 100
).round(2)

supplier_performance.to_csv(
    OUTPUT_DIR / "supplier_performance.csv",
    index=False
)

# ------------------------------------------------------------
# 7. SUPPLIER RISK SCORING
# ------------------------------------------------------------

print("\nCalculating supplier risk scores...")

# Higher risk score means greater supplier risk.

supplier_risk = supplier_performance.copy()

supplier_risk["reliability_risk"] = (
    100 - supplier_risk["simulated_on_time_rate"]
)

supplier_risk["lead_time_risk"] = (
    supplier_risk["contracted_lead_time_days"]
    / supplier_risk["contracted_lead_time_days"].max()
    * 100
)

supplier_risk["capacity_risk"] = (
    100
    - (
        supplier_risk["simulated_capacity"]
        / supplier_risk["simulated_capacity"].max()
        * 100
    )
)

# Weighted risk model
supplier_risk["supplier_risk_score"] = (
    supplier_risk["reliability_risk"] * 0.50
    + supplier_risk["lead_time_risk"] * 0.25
    + supplier_risk["capacity_risk"] * 0.25
).round(2)

# Risk classification
supplier_risk["risk_category"] = pd.cut(
    supplier_risk["supplier_risk_score"],
    bins=[-np.inf, 25, 45, 65, np.inf],
    labels=[
        "Low",
        "Medium",
        "High",
        "Critical"
    ]
)

supplier_risk = supplier_risk.sort_values(
    "supplier_risk_score",
    ascending=False
)

supplier_risk.to_csv(
    OUTPUT_DIR / "supplier_risk_scores.csv",
    index=False
)

# ------------------------------------------------------------
# 8. PRODUCT REVENUE DEPENDENCY
# ------------------------------------------------------------

print("\nCalculating supplier revenue dependency...")

dependency = (
    supplier_assignments.groupby(
        ["supplier_id", "supplier_name"]
    )
    .agg(
        assigned_products=("product_card_id", "nunique"),
        total_revenue=("total_revenue", "sum"),
        total_units=("total_units", "sum")
    )
    .reset_index()
)

total_product_revenue = dependency[
    "total_revenue"
].sum()

dependency["revenue_share_percentage"] = (
    dependency["total_revenue"]
    / total_product_revenue
    * 100
).round(2)

dependency = dependency.sort_values(
    "revenue_share_percentage",
    ascending=False
)

dependency.to_csv(
    OUTPUT_DIR / "supplier_dependency_analysis.csv",
    index=False
)

# ------------------------------------------------------------
# 9. SUPPLIER DISRUPTION SCENARIOS
# ------------------------------------------------------------

print("\nRunning supplier disruption scenarios...")

disruption_rows = []

for _, supplier in dependency.iterrows():

    supplier_id = supplier["supplier_id"]

    affected_revenue = supplier["total_revenue"]

    affected_units = supplier["total_units"]

    disruption_rows.append({
        "supplier_id": supplier_id,
        "supplier_name": supplier["supplier_name"],
        "affected_products": supplier["assigned_products"],
        "affected_revenue": affected_revenue,
        "revenue_at_risk_percentage": (
            supplier["revenue_share_percentage"]
        ),
        "affected_units": affected_units,
        "scenario": "Complete supplier disruption",
        "simulation_flag": True
    })

disruption_analysis = pd.DataFrame(
    disruption_rows
)

disruption_analysis.to_csv(
    OUTPUT_DIR / "supplier_disruption_scenarios.csv",
    index=False
)

# ------------------------------------------------------------
# 10. RISK SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SUPPLIER RISK DISTRIBUTION")
print("=" * 70)

print(
    supplier_risk["risk_category"]
    .value_counts()
    .to_string()
)

print("\n" + "=" * 70)
print("TOP 10 HIGHEST-RISK SUPPLIERS")
print("=" * 70)

print(
    supplier_risk[
        [
            "supplier_id",
            "supplier_name",
            "simulated_on_time_rate",
            "contracted_lead_time_days",
            "supplier_risk_score",
            "risk_category"
        ]
    ].head(10).to_string(index=False)
)

print("\n" + "=" * 70)
print("SUPPLIER REVENUE DEPENDENCY")
print("=" * 70)

print(
    dependency[
        [
            "supplier_id",
            "supplier_name",
            "assigned_products",
            "revenue_share_percentage"
        ]
    ].head(10).to_string(index=False)
)

# ------------------------------------------------------------
# 11. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SUPPLIER RELIABILITY ENGINE COMPLETED")
print("=" * 70)

print("Suppliers generated:", len(supplier_master))
print("Products assigned:", len(supplier_assignments))

print("\nReports generated:")

reports = [
    "supplier_product_assignments.csv",
    "supplier_performance.csv",
    "supplier_risk_scores.csv",
    "supplier_dependency_analysis.csv",
    "supplier_disruption_scenarios.csv"
]

for report in reports:
    print("-", report)

print("\nOutput directory:", OUTPUT_DIR)

print("\nNOTE:")
print("Supplier information and performance are simulated.")
print("They are not actual supplier records from DataCo.")

print("=" * 70)