# SUPPLYCHAIN 360 — End-to-End Supply Chain Intelligence & Analytics

An end-to-end data analytics portfolio project that brings together supply chain exploration, demand forecasting, inventory optimisation, delivery performance analysis, supplier risk assessment, and an interactive Power BI dashboard.

## Project overview

SUPPLYCHAIN 360 uses the DataCo supply chain dataset to investigate operational performance and demonstrate a complete analytics workflow:

- Data cleaning and exploratory data analysis (EDA)
- Daily demand analysis and forecasting model evaluation
- ABC product classification and inventory policy analysis
- Delivery performance and late-delivery analysis
- Supplier risk and dependency prioritisation
- Interactive reporting in Power BI

> **Data and modelling notes:** Supplier profiles, supplier performance, and supplier risk scenarios in this project are simulated for analytical demonstration. Inventory policy outputs are illustrative and depend on stated assumptions. Delivery metrics are calculated at the order-line level unless explicitly noted.

## Dashboard

The Power BI report is organised into five pages:

1. **Executive Overview** — revenue, orders, units, products, categories, and delivery KPIs.
2. **Demand Forecasting** — daily demand trends and forecasting model evaluation.
3. **Inventory Optimisation** — ABC analysis, demand classification, reorder policies, and inventory cost scenarios.
4. **Delivery Analytics** — delivery status, shipping-mode performance, and regional/category comparisons.
5. **Supplier Risk** — supplier risk, revenue dependency, prioritisation, and disruption scenarios.

The Power BI file is provided in `dashboard/` when uploaded. Open it with Power BI Desktop. Update data-source paths if Power BI prompts you to locate the CSV files.

## Key analytical findings

### Dataset and scope
- Cleaned dataset: **180,519 rows** and **46 columns**.
- Overall dataset revenue: approximately **$36.78 million**.
- Overall distinct orders: **65,752**.
- Forecasting, inventory, and delivery study period: **1 January 2015 – 30 September 2017**.

### Demand forecasting
- Daily demand series: **1,004 observations**.
- Average daily demand: approximately **373.79 units**.
- Best model in the fixed 90-day holdout comparison: **Simple Exponential Smoothing (SES)**, with WAPE of approximately **7.41%**.
- Rolling-origin evaluation is reported separately from the fixed holdout results.

### Inventory optimisation
- ABC classification: **6 A-class**, **5 B-class**, and **89 C-class products**.
- Demand classification: **18 smooth** and **2 intermittent** products.
- Operational policy outputs cover recently active products and use explicit service-level, ordering-cost, holding-cost, and lead-time assumptions.

### Delivery performance
- Study-period order lines: **171,962**.
- Delivered order lines: **164,572**.
- Late delivered order lines: **94,268**.
- Late rate among delivered order lines: approximately **57.28%**.
- The source field `late_delivery_risk` aligns with the recorded delivery status; it should not be interpreted as an independently validated predictive model.

### Supplier risk
- Supplier population: **15 simulated suppliers**.
- Priority distribution: **2 high**, **5 medium**, and **8 low** priority suppliers.
- Supplier dependency and risk scores are scenario-analysis outputs, not verified real-world supplier data.

## Repository structure

```text
SUPPLYCHAIN-360/
├── dashboard/       # Power BI report (.pbix)
├── data/
│   ├── processed/   # Cleaned and analytical datasets
│   └── README.md    # Dataset documentation
├── notebooks/       # Exploratory and modelling notebooks
├── reports/
│   ├── eda/
│   ├── forecasting/
│   ├── inventory/
│   ├── delivery/
│   └── supplier_risk/
├── sql/             # SQL analysis and queries
├── src/             # Python source scripts
├── README.md
├── requirements.txt
└── .gitignore
```

Folders will appear in GitHub as their files are added.

## Tools and technologies

- Python
- Pandas, NumPy, Matplotlib and statistical forecasting libraries
- SQL
- Power BI and DAX
- Jupyter Notebook

## Reproducibility

1. Clone or download this repository.
2. Install the packages listed in `requirements.txt`.
3. Review the scripts and notebooks in `src/` and `notebooks/`.
4. Use the documented processed datasets in `data/processed/`.
5. Open the Power BI report in `dashboard/` and reconnect data sources if required.

Exact package versions and execution commands will be documented as the project files are added.

## Data privacy and responsible use

Do not commit credentials, private customer information, raw personal data, or machine-specific files. The cleaned dataset excludes direct customer identifiers and contact details. Check all files before making the repository public.

## Author

**Kushal Chauhan**  
GitHub: [@Kushalchauhan3993](https://github.com/Kushalchauhan3993)
