from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# SUPPLYCHAIN 360 - SUPPLIER RISK PRIORITISATION ENGINE
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "reports" / "supplier_risk"
OUTPUT_DIR = ROOT / "reports" / "supplier_risk"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RISK_FILE = INPUT_DIR / "supplier_risk_scores.csv"
DEPENDENCY_FILE = INPUT_DIR / "supplier_dependency_analysis.csv"

print("=" * 70)
print("SUPPLYCHAIN 360 - SUPPLIER RISK PRIORITISATION ENGINE")
print("=" * 70)


# ============================================================
# 1. LOAD REPORTS
# ============================================================

print("\nLoading supplier reports...")

risk = pd.read_csv(RISK_FILE)
dependency = pd.read_csv(DEPENDENCY_FILE)

print(f"Supplier risk records: {len(risk)}")
print(f"Supplier dependency records: {len(dependency)}")


# ============================================================
# 2. VALIDATE REQUIRED COLUMNS
# ============================================================

risk_required = [
    "supplier_id",
    "supplier_name",
    "supplier_risk_score",
    "risk_category",
    "simulated_on_time_rate",
    "contracted_lead_time_days"
]

dependency_required = [
    "supplier_id",
    "assigned_products",
    "revenue_share_percentage"
]

for column in risk_required:
    if column not in risk.columns:
        raise ValueError(f"Missing column in risk report: {column}")

for column in dependency_required:
    if column not in dependency.columns:
        raise ValueError(
            f"Missing column in dependency report: {column}"
        )


# ============================================================
# 3. MERGE SUPPLIER DATA
# ============================================================

print("\nCombining supplier risk and dependency data...")

df = risk.merge(
    dependency[
        [
            "supplier_id",
            "assigned_products",
            "revenue_share_percentage"
        ]
    ],
    on="supplier_id",
    how="left"
)

df["assigned_products"] = (
    df["assigned_products"].fillna(0)
)

df["revenue_share_percentage"] = (
    df["revenue_share_percentage"].fillna(0)
)

df["assigned_products"] = (
    df["assigned_products"].astype(int)
)

print(f"Combined supplier records: {len(df)}")


# ============================================================
# 4. NORMALISE REVENUE DEPENDENCY
# ============================================================

print("\nCalculating normalised dependency scores...")

max_dependency = df["revenue_share_percentage"].max()

if max_dependency > 0:
    df["dependency_score"] = (
        df["revenue_share_percentage"] / max_dependency
    ) * 100
else:
    df["dependency_score"] = 0


# ============================================================
# 5. CALCULATE PRIORITY SCORE
# ============================================================

print("\nCalculating supplier priority scores...")

# Risk contributes 60%
# Revenue dependency contributes 40%

df["priority_score"] = (
    df["supplier_risk_score"] * 0.60
    + df["dependency_score"] * 0.40
)

df["priority_score"] = (
    df["priority_score"].clip(0, 100).round(2)
)


# ============================================================
# 6. CLASSIFY PRIORITY
# ============================================================

def classify_priority(score):

    if score >= 70:
        return "Critical Priority"

    elif score >= 50:
        return "High Priority"

    elif score >= 30:
        return "Medium Priority"

    else:
        return "Low Priority"


df["priority_category"] = (
    df["priority_score"].apply(classify_priority)
)


# ============================================================
# 7. IDENTIFY RISK AND DEPENDENCY COMBINATIONS
# ============================================================

print("\nIdentifying supplier risk combinations...")

def classify_supplier_position(row):

    high_risk = row["supplier_risk_score"] >= 45

    high_dependency = (
        row["revenue_share_percentage"] >= 10
    )

    if high_risk and high_dependency:
        return "High Risk - High Dependency"

    elif high_risk and not high_dependency:
        return "High Risk - Low Dependency"

    elif not high_risk and high_dependency:
        return "Low Risk - High Dependency"

    else:
        return "Low Risk - Low Dependency"


df["supplier_position"] = df.apply(
    classify_supplier_position,
    axis=1
)


# ============================================================
# 8. GENERATE MITIGATION RECOMMENDATIONS
# ============================================================

print("\nGenerating mitigation recommendations...")


def mitigation_action(row):

    position = row["supplier_position"]

    if position == "High Risk - High Dependency":

        return (
            "URGENT: Develop backup supplier, "
            "reduce dependency, increase safety stock "
            "and conduct supplier review."
        )

    elif position == "High Risk - Low Dependency":

        return (
            "Monitor supplier performance, "
            "evaluate alternative suppliers "
            "and review delivery commitments."
        )

    elif position == "Low Risk - High Dependency":

        return (
            "Maintain backup supplier, "
            "monitor concentration exposure "
            "and establish business continuity plans."
        )

    else:

        return (
            "Continue regular supplier monitoring "
            "and periodic performance reviews."
        )


df["mitigation_recommendation"] = df.apply(
    mitigation_action,
    axis=1
)


# ============================================================
# 9. RANK SUPPLIERS
# ============================================================

print("\nRanking suppliers...")

df = df.sort_values(
    by="priority_score",
    ascending=False
).reset_index(drop=True)

df["priority_rank"] = range(1, len(df) + 1)


# ============================================================
# 10. CREATE FINAL REPORT
# ============================================================

final_columns = [
    "priority_rank",
    "supplier_id",
    "supplier_name",
    "supplier_risk_score",
    "risk_category",
    "simulated_on_time_rate",
    "contracted_lead_time_days",
    "assigned_products",
    "revenue_share_percentage",
    "dependency_score",
    "priority_score",
    "priority_category",
    "supplier_position",
    "mitigation_recommendation"
]

final_report = df[final_columns].copy()

output_file = (
    OUTPUT_DIR / "supplier_risk_prioritisation.csv"
)

final_report.to_csv(output_file, index=False)


# ============================================================
# 11. PRIORITY DISTRIBUTION
# ============================================================

priority_distribution = (
    final_report["priority_category"]
    .value_counts()
    .rename_axis("priority_category")
    .reset_index(name="supplier_count")
)

priority_distribution.to_csv(
    OUTPUT_DIR / "supplier_priority_distribution.csv",
    index=False
)


# ============================================================
# 12. RISK POSITION SUMMARY
# ============================================================

position_summary = (
    final_report.groupby("supplier_position")
    .agg(
        supplier_count=("supplier_id", "count"),
        average_risk_score=("supplier_risk_score", "mean"),
        average_revenue_dependency=(
            "revenue_share_percentage", "mean"
        ),
        total_assigned_products=("assigned_products", "sum")
    )
    .reset_index()
)

position_summary["average_risk_score"] = (
    position_summary["average_risk_score"].round(2)
)

position_summary["average_revenue_dependency"] = (
    position_summary["average_revenue_dependency"].round(2)
)

position_summary.to_csv(
    OUTPUT_DIR / "supplier_risk_position_summary.csv",
    index=False
)


# ============================================================
# 13. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("SUPPLIER PRIORITY DISTRIBUTION")
print("=" * 70)

print(priority_distribution.to_string(index=False))


print("\n" + "=" * 70)
print("TOP 10 SUPPLIER PRIORITIES")
print("=" * 70)

display_columns = [
    "priority_rank",
    "supplier_id",
    "supplier_name",
    "supplier_risk_score",
    "revenue_share_percentage",
    "priority_score",
    "priority_category",
    "supplier_position"
]

print(
    final_report[display_columns]
    .head(10)
    .to_string(index=False)
)


print("\n" + "=" * 70)
print("SUPPLIERS REQUIRING URGENT ATTENTION")
print("=" * 70)

urgent = final_report[
    final_report["supplier_position"]
    == "High Risk - High Dependency"
]

if len(urgent) > 0:

    print(
        urgent[
            [
                "supplier_id",
                "supplier_name",
                "supplier_risk_score",
                "revenue_share_percentage",
                "mitigation_recommendation"
            ]
        ].to_string(index=False)
    )

else:

    print("No suppliers fall into the high-risk, high-dependency group.")


# ============================================================
# 14. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("SUPPLIER RISK PRIORITISATION COMPLETED")
print("=" * 70)

print(f"Suppliers analysed: {len(final_report)}")

print("\nReports generated:")
print("- supplier_risk_prioritisation.csv")
print("- supplier_priority_distribution.csv")
print("- supplier_risk_position_summary.csv")

print(f"\nOutput directory: {OUTPUT_DIR}")

print("\nNOTE:")
print("Supplier information and performance are simulated.")
print("Priority scores are illustrative decision-support metrics.")

print("=" * 70)