from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# SUPPLYCHAIN 360 - INVENTORY OPTIMISATION ENGINE
# ============================================================

print("=" * 70)
print("SUPPLYCHAIN 360 - INVENTORY OPTIMISATION ENGINE")
print("=" * 70)


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEANED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "supplychain_cleaned.csv"
)

WEEKLY_MATRIX_PATH = (
    PROJECT_ROOT
    / "reports"
    / "product_analysis"
    / "top_20_weekly_demand_matrix.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "inventory_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATE_COL = "order_date_(dateorders)"
PRODUCT_ID_COL = "product_card_id"
PRODUCT_NAME_COL = "product_name"
REVENUE_COL = "sales"
PRICE_COL = "product_price"

STUDY_START = "2015-01-01"
STUDY_END = "2017-10-01"

SERVICE_LEVEL = 0.95
ORDERING_COST = 50.0
ANNUAL_HOLDING_RATE = 0.20

LEAD_TIMES = [1, 2, 4]
BASELINE_LEAD_TIME = 2

Z_VALUE = norm.ppf(SERVICE_LEVEL)


# ============================================================
# 2. LOAD AND FILTER DATA
# ============================================================

print("\nLoading datasets...")

if not CLEANED_DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cleaned dataset not found: {CLEANED_DATA_PATH}"
    )

if not WEEKLY_MATRIX_PATH.exists():
    raise FileNotFoundError(
        f"Weekly demand matrix not found: {WEEKLY_MATRIX_PATH}"
    )

df = pd.read_csv(CLEANED_DATA_PATH)

print("Original cleaned records:", len(df))

# Parse dates first
df[DATE_COL] = pd.to_datetime(
    df[DATE_COL],
    errors="coerce"
)

# ------------------------------------------------------------
# IMPORTANT: Apply the study-period filter BEFORE ABC analysis
# ------------------------------------------------------------

df = df.dropna(subset=[DATE_COL]).copy()

df = df[
    (df[DATE_COL] >= STUDY_START)
    & (df[DATE_COL] < STUDY_END)
].copy()

print("\nSTUDY PERIOD FILTER")
print("-" * 50)
print("Study start:", STUDY_START)
print("Study end:", "2017-09-30")
print("Records after filtering:", len(df))
print("Unique products:", df[PRODUCT_ID_COL].nunique())

# Expected:
# Records: 171962
# Unique products: 100

if df.empty:
    raise ValueError("No records available after date filtering.")


# ============================================================
# 3. PRODUCT INFORMATION
# ============================================================

df[PRODUCT_ID_COL] = pd.to_numeric(
    df[PRODUCT_ID_COL],
    errors="coerce"
)

df[REVENUE_COL] = pd.to_numeric(
    df[REVENUE_COL],
    errors="coerce"
)

df[PRICE_COL] = pd.to_numeric(
    df[PRICE_COL],
    errors="coerce"
)

product_info = (
    df.groupby(PRODUCT_ID_COL)
    .agg(
        product_name=(PRODUCT_NAME_COL, "first"),
        median_product_price=(PRICE_COL, "median"),
        total_revenue=(REVENUE_COL, "sum")
    )
    .reset_index()
)

product_info = product_info.dropna(
    subset=[PRODUCT_ID_COL]
)

product_info[PRODUCT_ID_COL] = (
    product_info[PRODUCT_ID_COL].astype(int)
)

product_name_map = dict(
    zip(
        product_info[PRODUCT_ID_COL],
        product_info["product_name"]
    )
)


# ============================================================
# 4. ABC ANALYSIS
# ============================================================

print("\nPerforming ABC analysis...")

abc = product_info[
    [
        PRODUCT_ID_COL,
        "product_name",
        "total_revenue"
    ]
].copy()

abc = abc.sort_values(
    "total_revenue",
    ascending=False
).reset_index(drop=True)

total_revenue = abc["total_revenue"].sum()

if total_revenue <= 0:
    raise ValueError("Total revenue must be positive for ABC analysis.")

abc["revenue_percentage"] = (
    abc["total_revenue"] / total_revenue
) * 100

abc["cumulative_revenue_percentage"] = (
    abc["revenue_percentage"].cumsum()
)

# Classification using cumulative revenue contribution
abc["ABC_Class"] = np.select(
    [
        abc["cumulative_revenue_percentage"] <= 80,
        abc["cumulative_revenue_percentage"] <= 95
    ],
    [
        "A",
        "B"
    ],
    default="C"
)

abc["revenue_percentage"] = (
    abc["revenue_percentage"].round(2)
)

abc["cumulative_revenue_percentage"] = (
    abc["cumulative_revenue_percentage"].round(2)
)

abc.to_csv(
    OUTPUT_DIR / "abc_analysis.csv",
    index=False
)

abc_summary = (
    abc.groupby("ABC_Class")
    .agg(
        products=(PRODUCT_ID_COL, "count"),
        revenue=("total_revenue", "sum")
    )
)

print("\nABC CLASS DISTRIBUTION")
print(abc_summary)


# ============================================================
# 5. LOAD WEEKLY PRODUCT DEMAND MATRIX
# ============================================================

print("\nLoading weekly product demand matrix...")

weekly_raw = pd.read_csv(WEEKLY_MATRIX_PATH)

if weekly_raw.empty:
    raise ValueError("Weekly demand matrix is empty.")

# The matrix should contain a week/date column and product ID columns.
# Identify the date column using common column names first.

possible_date_columns = [
    "week",
    "week_start",
    "date",
    "week_date",
    "Unnamed: 0"
]

date_matrix_col = None

for col in possible_date_columns:
    if col in weekly_raw.columns:
        date_matrix_col = col
        break

# If no recognised date column exists, check the first column.
if date_matrix_col is None:
    first_col = weekly_raw.columns[0]

    parsed_dates = pd.to_datetime(
        weekly_raw[first_col],
        errors="coerce"
    )

    if parsed_dates.notna().sum() > 0:
        date_matrix_col = first_col

if date_matrix_col is None:
    raise ValueError(
        "Could not identify the week/date column in the weekly matrix."
    )

weekly = weekly_raw.copy()

weekly[date_matrix_col] = pd.to_datetime(
    weekly[date_matrix_col],
    errors="coerce"
)

weekly = weekly.dropna(
    subset=[date_matrix_col]
).copy()

weekly = weekly.sort_values(
    date_matrix_col
).reset_index(drop=True)

# Remaining columns should represent product IDs.
product_columns = []

for col in weekly.columns:
    if col == date_matrix_col:
        continue

    try:
        product_id = int(float(str(col)))

        if product_id in product_name_map:
            product_columns.append(col)

    except (ValueError, TypeError):
        continue

if not product_columns:
    raise ValueError(
        "No matching product columns found in weekly demand matrix."
    )

weekly_demand = weekly[
    [date_matrix_col] + product_columns
].copy()

weekly_demand = weekly_demand.set_index(
    date_matrix_col
)

# Convert demand values to numeric.
weekly_demand = weekly_demand.apply(
    pd.to_numeric,
    errors="coerce"
).fillna(0)

weekly_demand.columns = [
    int(float(str(col)))
    for col in weekly_demand.columns
]

weekly_demand = weekly_demand.clip(lower=0)

print("Weekly observations:", len(weekly_demand))
print("Products in weekly dataset:", len(weekly_demand.columns))


# ============================================================
# 6. DEMAND PATTERN CLASSIFICATION
# ============================================================

print("\nClassifying product demand patterns...")

classification_results = []

for product_id in weekly_demand.columns:

    demand = weekly_demand[product_id].astype(float)

    total_periods = len(demand)

    non_zero_demand = demand[demand > 0]

    non_zero_periods = len(non_zero_demand)

    if non_zero_periods == 0:
        adi = np.inf
        cv_squared = np.inf
        pattern = "No Demand"

    else:

        # Average Demand Interval
        adi = total_periods / non_zero_periods

        # Squared coefficient of variation
        mean_demand = non_zero_demand.mean()
        std_demand = non_zero_demand.std(ddof=0)

        if mean_demand > 0:
            cv_squared = (
                std_demand / mean_demand
            ) ** 2
        else:
            cv_squared = np.inf

        # Syntetos-Boylan demand classification
        if adi < 1.32 and cv_squared < 0.49:
            pattern = "Smooth"

        elif adi < 1.32 and cv_squared >= 0.49:
            pattern = "Erratic"

        elif adi >= 1.32 and cv_squared < 0.49:
            pattern = "Intermittent"

        else:
            pattern = "Lumpy"

    classification_results.append(
        {
            PRODUCT_ID_COL: product_id,
            "product_name": product_name_map.get(
                product_id,
                "Unknown"
            ),
            "ADI": adi,
            "CV_Squared": cv_squared,
            "demand_pattern": pattern
        }
    )

classification = pd.DataFrame(
    classification_results
)

classification = classification.merge(
    abc[
        [PRODUCT_ID_COL, "ABC_Class"]
    ],
    on=PRODUCT_ID_COL,
    how="left"
)

classification = classification[
    [
        PRODUCT_ID_COL,
        "product_name",
        "ABC_Class",
        "ADI",
        "CV_Squared",
        "demand_pattern"
    ]
]

classification["ADI"] = (
    classification["ADI"].replace(
        [np.inf, -np.inf],
        np.nan
    ).round(3)
)

classification["CV_Squared"] = (
    classification["CV_Squared"].replace(
        [np.inf, -np.inf],
        np.nan
    ).round(3)
)

classification.to_csv(
    OUTPUT_DIR / "demand_classification.csv",
    index=False
)

print("\nDEMAND PATTERN DISTRIBUTION")
print(
    classification["demand_pattern"].value_counts()
)


# ============================================================
# 7. IDENTIFY RECENTLY ACTIVE PRODUCTS
# ============================================================

print("\nIdentifying recently active products...")

TEST_PERIOD_WEEKS = 12

if len(weekly_demand) < TEST_PERIOD_WEEKS:
    raise ValueError(
        "Insufficient weekly observations for recent activity analysis."
    )

recent_demand = weekly_demand.tail(
    TEST_PERIOD_WEEKS
)

recently_active_products = []

for product_id in weekly_demand.columns:

    recent_units = recent_demand[product_id].sum()

    if recent_units > 0:
        recently_active_products.append(product_id)

inactive_products = [
    product_id
    for product_id in weekly_demand.columns
    if product_id not in recently_active_products
]

print("Total analysed products:", len(weekly_demand.columns))
print("Recently active products:", len(recently_active_products))
print("Excluded inactive products:", len(inactive_products))

if not recently_active_products:
    raise ValueError(
        "No recently active products found."
    )


# ============================================================
# 8. INVENTORY POLICY CALCULATIONS
# ============================================================

print("\nCalculating inventory policies...")

inventory_policy_rows = []

baseline_policy_rows = []

for product_id in recently_active_products:

    demand = weekly_demand[product_id].astype(float)

    average_weekly_demand = demand.mean()

    weekly_std = demand.std(ddof=0)

    if average_weekly_demand <= 0:
        continue

    # Annual demand estimate
    annual_demand = average_weekly_demand * 52

    # Product price used for illustrative holding-cost estimate
    price_row = product_info[
        product_info[PRODUCT_ID_COL] == product_id
    ]

    if price_row.empty:
        continue

    unit_price = price_row[
        "median_product_price"
    ].iloc[0]

    if pd.isna(unit_price) or unit_price <= 0:
        continue

    annual_holding_cost_per_unit = (
        unit_price * ANNUAL_HOLDING_RATE
    )

    if annual_holding_cost_per_unit <= 0:
        continue

    # Economic Order Quantity
    eoq = np.sqrt(
        (
            2
            * annual_demand
            * ORDERING_COST
        )
        / annual_holding_cost_per_unit
    )

    eoq_units = int(np.ceil(eoq))

    product_name = product_name_map.get(
        product_id,
        "Unknown"
    )

    product_abc_class = abc.loc[
        abc[PRODUCT_ID_COL] == product_id,
        "ABC_Class"
    ].iloc[0]

    product_pattern = classification.loc[
        classification[PRODUCT_ID_COL] == product_id,
        "demand_pattern"
    ].iloc[0]

    for lead_time in LEAD_TIMES:

        # Safety stock
        safety_stock = (
            Z_VALUE
            * weekly_std
            * np.sqrt(lead_time)
        )

        # Reorder point
        reorder_point = (
            average_weekly_demand * lead_time
            + safety_stock
        )

        inventory_policy_rows.append(
            {
                PRODUCT_ID_COL: product_id,
                "product_name": product_name,
                "ABC_Class": product_abc_class,
                "demand_pattern": product_pattern,
                "lead_time_weeks": lead_time,
                "average_weekly_demand": average_weekly_demand,
                "weekly_demand_std": weekly_std,
                "service_level": SERVICE_LEVEL,
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "EOQ_units": eoq_units,
                "annual_demand": annual_demand,
                "unit_price": unit_price,
                "annual_holding_cost_per_unit": (
                    annual_holding_cost_per_unit
                )
            }
        )

        if lead_time == BASELINE_LEAD_TIME:

            baseline_policy_rows.append(
                {
                    PRODUCT_ID_COL: product_id,
                    "product_name": product_name,
                    "ABC_Class": product_abc_class,
                    "demand_pattern": product_pattern,
                    "average_weekly_demand": average_weekly_demand,
                    "weekly_demand_std": weekly_std,
                    "lead_time_weeks": lead_time,
                    "safety_stock": safety_stock,
                    "reorder_point": reorder_point,
                    "EOQ_units": eoq_units,
                    "unit_price": unit_price
                }
            )


# Convert to DataFrames
inventory_scenarios = pd.DataFrame(
    inventory_policy_rows
)

baseline_policy = pd.DataFrame(
    baseline_policy_rows
)

if inventory_scenarios.empty:
    raise ValueError(
        "Inventory policy calculations produced no results."
    )


# Round numerical columns
for column in [
    "average_weekly_demand",
    "weekly_demand_std",
    "safety_stock",
    "reorder_point",
    "unit_price",
    "annual_holding_cost_per_unit"
]:
    inventory_scenarios[column] = (
        inventory_scenarios[column].round(2)
    )

for column in [
    "average_weekly_demand",
    "weekly_demand_std",
    "safety_stock",
    "reorder_point",
    "unit_price"
]:
    baseline_policy[column] = (
        baseline_policy[column].round(2)
    )

inventory_scenarios.to_csv(
    OUTPUT_DIR / "inventory_policy_scenarios.csv",
    index=False
)

baseline_policy.to_csv(
    OUTPUT_DIR / "baseline_inventory_policy.csv",
    index=False
)


# ============================================================
# 9. REORDER POINT SCENARIO ANALYSIS
# ============================================================

reorder_point_scenarios = inventory_scenarios[
    [
        PRODUCT_ID_COL,
        "product_name",
        "lead_time_weeks",
        "average_weekly_demand",
        "safety_stock",
        "reorder_point"
    ]
].copy()

reorder_point_scenarios.to_csv(
    OUTPUT_DIR / "reorder_point_scenarios.csv",
    index=False
)


# ============================================================
# 10. INVENTORY COST ANALYSIS
# ============================================================

print("\nEstimating illustrative inventory costs...")

inventory_cost_rows = []

for _, row in baseline_policy.iterrows():

    product_id = row[PRODUCT_ID_COL]

    # Use unrounded calculations for cost estimation
    original_demand = weekly_demand[product_id].astype(float)

    average_weekly_demand = original_demand.mean()

    annual_demand = average_weekly_demand * 52

    unit_price = row["unit_price"]

    annual_holding_cost_per_unit = (
        unit_price * ANNUAL_HOLDING_RATE
    )

    eoq_units = row["EOQ_units"]

    safety_stock = row["safety_stock"]

    # Average cycle inventory
    average_cycle_stock = eoq_units / 2

    # Average inventory includes cycle stock and safety stock
    average_inventory = (
        average_cycle_stock + safety_stock
    )

    # Estimated annual holding cost
    annual_holding_cost = (
        average_inventory
        * annual_holding_cost_per_unit
    )

    # Estimated annual ordering cost
    if eoq_units > 0:
        annual_ordering_cost = (
            annual_demand / eoq_units
        ) * ORDERING_COST
    else:
        annual_ordering_cost = 0

    total_annual_inventory_cost = (
        annual_holding_cost
        + annual_ordering_cost
    )

    inventory_cost_rows.append(
        {
            PRODUCT_ID_COL: product_id,
            "product_name": row["product_name"],
            "ABC_Class": row["ABC_Class"],
            "EOQ_units": eoq_units,
            "average_cycle_stock": average_cycle_stock,
            "safety_stock": safety_stock,
            "average_inventory": average_inventory,
            "annual_holding_cost": annual_holding_cost,
            "annual_ordering_cost": annual_ordering_cost,
            "total_annual_inventory_cost": (
                total_annual_inventory_cost
            )
        }
    )

inventory_cost_analysis = pd.DataFrame(
    inventory_cost_rows
)

cost_columns = [
    "average_cycle_stock",
    "safety_stock",
    "average_inventory",
    "annual_holding_cost",
    "annual_ordering_cost",
    "total_annual_inventory_cost"
]

inventory_cost_analysis[cost_columns] = (
    inventory_cost_analysis[cost_columns].round(2)
)

inventory_cost_analysis.to_csv(
    OUTPUT_DIR / "inventory_cost_analysis.csv",
    index=False
)


# ============================================================
# 11. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("ABC ANALYSIS SUMMARY")
print("=" * 70)

print(
    abc[
        [
            PRODUCT_ID_COL,
            "product_name",
            "total_revenue",
            "revenue_percentage",
            "cumulative_revenue_percentage",
            "ABC_Class"
        ]
    ].head(15).to_string(index=False)
)


print("\n" + "=" * 70)
print("DEMAND CLASSIFICATION SUMMARY")
print("=" * 70)

print(
    classification.to_string(index=False)
)


print("\n" + "=" * 70)
print("BASELINE INVENTORY POLICY - TWO WEEK LEAD TIME")
print("=" * 70)

print(
    baseline_policy[
        [
            "product_name",
            "average_weekly_demand",
            "safety_stock",
            "reorder_point",
            "EOQ_units"
        ]
    ].to_string(index=False)
)


print("\n" + "=" * 70)
print("INVENTORY COST ANALYSIS SUMMARY")
print("=" * 70)

print(
    inventory_cost_analysis[
        [
            "product_name",
            "average_inventory",
            "annual_holding_cost",
            "annual_ordering_cost",
            "total_annual_inventory_cost"
        ]
    ].to_string(index=False)
)


# ============================================================
# 12. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("INVENTORY OPTIMISATION COMPLETED")
print("=" * 70)

print("\nStudy-period records:", len(df))
print("Study-period products:", df[PRODUCT_ID_COL].nunique())

print(
    "\nRecently active products:",
    len(recently_active_products)
)

print(
    "Inventory policies generated:",
    len(inventory_scenarios)
)

print("\nReports generated:")

reports = [
    "abc_analysis.csv",
    "baseline_inventory_policy.csv",
    "demand_classification.csv",
    "inventory_cost_analysis.csv",
    "inventory_policy_scenarios.csv",
    "reorder_point_scenarios.csv"
]

for report in reports:
    print("-", report)

print("\nOutput directory:", OUTPUT_DIR)

print("\n" + "=" * 70)