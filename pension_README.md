# Government Pension Data Analysis
### Senior Data Analyst Portfolio Project | Pooja Vanka

[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://python.org)
[![pandas](https://img.shields.io/badge/pandas-2.x-green)](https://pandas.pydata.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Overview

End-to-end data analysis project on a synthetic government pension dataset (10,000 records modeled after NYSLRS-style systems). Demonstrates the full data analyst workflow from ETL and data governance through statistical analysis, A/B testing, predictive modeling, and dashboard visualization.

**Dataset:** 10,000 synthetic pension records | 15 features  
**Tools:** Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, scipy

---

## Skills Demonstrated

| Skill | Details |
|---|---|
| **ETL & Data Pipeline** | Synthetic data generation, extraction, transformation, loading |
| **Data Wrangling** | pandas / NumPy — cleaning, reshaping, feature engineering |
| **Data Quality & Governance** | Rule-based validation, anomaly detection, 98.5% quality pass rate |
| **Exploratory Data Analysis** | Descriptive stats, distributions, correlation analysis |
| **KPI Reporting** | Pension fund summary dashboard — benefits, ratios, headcount |
| **Statistical Analysis** | Descriptive stats, correlation matrix, tier-level breakdowns |
| **A/B Testing** | Independent t-test, Cohen's d effect size, p-value interpretation |
| **Predictive Analytics** | Linear Regression — 94.8% R² benefit forecasting model |
| **Data Visualization** | 9-panel matplotlib/seaborn dashboard |
| **Root Cause Analysis** | Identified and resolved 150 data quality issues |

---

## Key Results

```
Records Analyzed    :  9,850  (after data quality cleanup)
Data Quality Rate   :  98.5%
Prediction Model R² :  94.8%  (Linear Regression)
MAE                 :  $1,785
A/B Test (T4 vs T5) :  p = 0.356  (no significant difference)
Avg Annual Benefit  :  $21,123
Avg Years of Service:  17.6 years
```

---

## Dashboard Preview

![Pension Analysis Dashboard](pension_dashboard.png)

*9-panel dashboard covering: benefit distributions, tier comparisons, member status, years of service correlation, department analysis, A/B test results, regression model accuracy, replacement ratios, and regional liability.*

---

## Project Structure

```
pension-data-analysis/
│
├── pension_data_analysis.py   # Main analysis script
├── pension_dashboard.png      # Output visualization dashboard
└── README.md                  # Project documentation
```

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/poojavanka/pension-data-analysis.git
cd pension-data-analysis

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn scipy

# 3. Run the analysis
python pension_data_analysis.py
```

---

## Sample Output

```
╔══════════════════════════════════════╗
║         PENSION FUND KPI SUMMARY     ║
╠══════════════════════════════════════╣
║  Total Employees                9,850 ║
║  Avg Annual Benefit           $21,123 ║
║  Median Final Avg Salary      $71,838 ║
║  Avg Years of Service         17.6 yrs║
║  Avg Replacement Ratio          29.5% ║
║  Active Members                 5,340 ║
║  Retired Members                3,040 ║
╚══════════════════════════════════════╝
```

---

## Author

**Pooja Vanka** — Senior Data Analyst  
9+ years delivering data insights across government and enterprise environments.

- LinkedIn: [linkedin.com/in/poojavanka](https://linkedin.com/in/poojavanka)  
- Email: Vankapooja2@gmail.com

---

*This dataset is synthetically generated for portfolio demonstration purposes.*
