# SUPPLYCHAIN 360 – setup (≈5 minutes)

Open `SUPPLYCHAIN-360_dashboard.pbix`. Your data model is untouched; only the report pages were rebuilt (5 pages, 94 visuals, dark theme, page navigator).

## 1. Import two small tables (Page 2 needs them)
Home → Get data → Text/CSV → load each file, and name the tables exactly:
- `FactModelComparison.csv`  → table **FactModelComparison**
- `FactForecastPredictions.csv` → table **FactForecastPredictions** (set `date` to Date type)

Do NOT create relationships for them (keep them disconnected). Until imported, 6 visuals on Page 2 show "can't display".

## 2. Model touch-ups
- Table view → FactDailyDemand[day_name] → Column tools → Sort by column → `day_of_week` (so Mon–Sun order is correct).
- Model view: delete or deactivate auto-detected relationships on non-key columns (e.g. safety_stock, average_weekly_demand, product_name links between summary tables). Blueprint rule: don't connect aggregated tables.
- DimDate is not related to FactSupplyChain. The trend chart uses OrderDate's built-in date hierarchy, so it works anyway.

## 3. Known data notes
- Full-dataset late rate is **57.29%** (Page 1). The **57.28%** in the blueprint is the study-period figure (Page 4).
- Hold-out vs rolling-origin WAPE are shown as separate series – XGBoost is 8.56% hold-out, 8.16% rolling.
- Supplier data is simulated (disclosure on Page 5). Disruption table pulls risk score/priority via the supplier_id relationships.
